"""Local Stage 1: visible-material atlas and explicit evidence/abstention, never a paint operation."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import math
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from extract import configure, digest, extract, json_read, new_destination, require, source_names, validate_cache
import cel
BG, HAIR, FACE, ARM, LEG, NECK, CLOTH, SHOE, ACC, UNKNOWN = range(10)
COLORS = np.uint8([[237,241,246],[135,110,203],[237,180,90],[224,121,104],[226,137,183],
                   [174,121,60],[37,157,133],[86,103,169],[213,76,114],[112,118,130]])
RISK = {
    1:"no visible-region assignment or weak parser agreement",
    2:"semantic boundary or fractional opacity",
    4:"jaw, hair and neckline can overlap",
    8:"component geometry and parser ownership disagree",
    16:"small or patterned ornament; verify host before editing",
    32:"material disagrees with spatially separate samples",
    64:"hair overlap or unstable line junction",
    128:"flat-colour geometry inference without direct model support",
}
PAINT = ["outside","base","shadow","highlight","ink"]


def raster(path):
    with Image.open(path) as im:
        return np.array(im)


def save_image(path, arr):
    with path.open("xb") as f:
        Image.fromarray(arr).save(f,format="PNG")


def disc(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*max(1,round(r))+1,)*2)


def dilate(mask, r):
    return cv2.dilate(mask.astype(np.uint8), disc(r)) != 0


def connected(mask, minimum):
    n, ids, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    keep = stats[:,4] >= minimum
    keep[0] = False
    return keep[ids]


def box_stats(mask):
    x,y,w,h = cv2.boundingRect(mask.astype(np.uint8))
    return (x,y,w,h)


def segments(mask, minimum):
    n, ids, stats, _ = cv2.connectedComponentsWithStats(np.uint8(mask))
    for i in range(1,n):
        x,y,w,h,area = map(int, stats[i])
        if area >= minimum:
            sl = np.s_[y:y+h,x:x+w]
            yield sl,ids[sl] == i,(x,y,w,h,area)


def face_geometry(cls, det):
    # A face includes its features, not just skin. Use a sufficiently large connected
    # parser component. A peaked jaw is estimated from its lowest columns, not the
    # global centre line; the chin moves when the head turns.
    shapes = [s for s in segments(cls == FACE, 36)]
    if not shapes:
        return None
    sl, region, (x,y,w,h,area) = max(shapes,key=lambda s:s[2][-1])
    if not (0.45 < w/h < 2.4 and 0.15*w*h < area and w > 16):
        return None
    yy,xx = np.nonzero(region)
    low = np.percentile(yy,97)
    chin_x = float(np.median(xx[yy>=low])) + x
    chin_x = float(np.clip(chin_x,x+.29*w,x+.71*w))
    chin_y = float(np.percentile(yy,99.6)) + y
    joints = det["pose"]["joints"]
    shoulders = [joints.get(side+"_shoulder",{}) for side in ("left","right")]
    limit = chin_y + .43*w
    if all(j.get("status") == "projected" for j in shoulders):
        sy = np.mean([j["xy"][1] for j in shoulders])
        if chin_y+.08*w < sy < chin_y+1.1*w:
            limit = min(limit, sy-.045*w)
    return dict(x=x,y=y,w=w,h=h,cx=chin_x,cy=chin_y,bottom=float(limit))


def jaw_material(cls, lab, flags, geo):
    if not geo:
        return {"status":"abstain", "reason":"no supported face geometry"}
    h,w=cls.shape
    cx,cy,fw = geo["cx"],geo["cy"],geo["w"]
    y,x = np.ogrid[:h,:w]
    dx = np.abs(x-cx)/fw
    # Skin colour is estimated per subject. Require chromatic compatibility
    # even in shadow; a blue collar or a magenta bow cannot bridge two skin islands.
    values = lab[(cls==FACE) & (y < cy-.11*fw) & (dx < .35)]
    if len(values)<60:
        return {"status":"abstain", "reason":"insufficient face-colour support"}
    L,A,B = np.median(values,axis=0).astype(float)
    l,a,b = (z.astype(np.float32) for z in cv2.split(lab))
    chroma = (np.abs(a-A) <= 16) & (np.abs(b-B) <= 10)
    warm = ((b >= max(129,B-6)) & (a >= 129)) if B>=129 and A>=129 else (np.abs(a-A)+np.abs(b-B) <= 11)
    shade = l < L-17
    neck_zone = (dx <= .30) & (y >= cy - fw*(.044+.39*dx)) & (y <= geo["bottom"])
    knot = (dx <= .38) & (y >= cy - .17*fw) & (y <= geo["bottom"]+.06*fw)
    risk = knot & (cls!=BG)
    flags[risk] |= 4
    skin = neck_zone & chroma & warm & (l > max(30,L-115))
    # Even if there is no collar, do not move a lit cheek into the neck.
    skin &= (cls != FACE) | shade | (y>=cy)
    skin &= np.isin(cls,[HAIR,ACC,NECK,ARM,FACE,CLOTH,UNKNOWN])
    skin = connected(skin, max(6,round(.002*fw*fw)))
    revised = skin & (cls != NECK)
    cls[revised] = NECK
    flags[revised] |= 8
    return {"status":"candidate" if skin.any() else "abstain", "face_geometry":geo,
            "skin_lab_u8":[L,A,B],"changed_px":int(revised.sum()),"support_px":int(skin.sum())}


def repeating_fabric(cls, lab, flags, det, geo):
    # Unlike centre-distance tests, colour support requires other visible fabric
    # samples from spatially distinct cells, as well as a plausible garment region.
    H,W = cls.shape
    short = min(H,W)
    joints = det["pose"]["joints"]
    scale = geo["w"] if geo else short*.16
    shoulders = [v["xy"][1] for k,v in joints.items() if k.endswith("shoulder") and v["status"]=="projected"]
    knees = [v["xy"][1] for k,v in joints.items() if k.endswith("knee") and v["status"]=="projected"]
    lower_head = geo["bottom"] if geo else min(shoulders, default=0)
    upper_leg = min(knees, default=H*.66)
    y,x = np.ogrid[:H,:W]
    base = cls.copy()
    core = (base==CLOTH) & ~dilate(base!=CLOTH, max(1,short*.002))
    # Count bins of signed opponent chroma, retaining hue under mild shading.
    # Require sufficiently distinctive colours, not greys that match unrelated objects.
    a,b = (lab[...,k].astype(np.int16)-128 for k in (1,2))
    chroma = np.hypot(a.astype(np.float32), b.astype(np.float32))
    hue = (np.arctan2(b,a)+np.pi)*(36/(2*np.pi))
    bucket = (np.int32(np.rint(hue)) % 36)
    fabric = core & (chroma>17) & (lab[...,0]>72)
    support = np.zeros((36,),np.int32)
    tiles = np.zeros((36,),np.int32)
    size = max(16,round(scale*.45))
    py,px=np.nonzero(fabric)
    if len(py):
        groups=bucket[py,px]
        key=groups + 36*((py//size)*((W+size-1)//size)+px//size)
        support=np.bincount(groups,minlength=36)
        tiles=np.bincount(np.unique(key)%36,minlength=36)
    valid = (support+np.roll(support,1)+np.roll(support,-1) >= max(45,round(.012*core.sum()),round(.025*scale**2))) & (tiles>=2)
    # This stage transfers only chromatic cloth islands. Printed badges and metal
    # relief remain separate if compact or brightly contrasting in colour.
    repeated = valid[bucket] & (chroma>18) & (lab[...,0]>80)
    overlap = (base==ACC) & repeated & (y>=lower_head) & (y < upper_leg)
    foreign = connected(overlap, max(12, round(.0016*scale**2)))
    candidates=[]
    for sl, region, (l,t,w,h,n) in segments(base==ACC, max(9,round(.0005*scale**2))):
        if t+h < lower_head:
            continue
        selected = foreign[sl] & region
        is_panel = n >= .055*scale**2 and (max(w,h)>.49*scale or n>.18*scale**2)
        if is_panel and selected.sum() >= max(10,.045*n):
            # A far-away skirt in the same pink as a bow is not support
            # for treating that bow as cloth. Require an independent nearby panel.
            pad=max(10,round(.68*scale))
            nearby=np.s_[max(0,t-pad):min(H,t+h+pad),max(0,l-pad):min(W,l+w+pad)]
            evidence=np.bincount(bucket[nearby][fabric[nearby]],minlength=36)
            local_hits=evidence+np.roll(evidence,1)+np.roll(evidence,-1)
            selected &= local_hits[bucket[sl]] >= max(24,round(.02*scale**2))
            if selected.sum()<max(8,.028*n):
                flags[sl][region]|=16
                continue
            cls[sl][selected]=CLOTH
            flags[sl][selected] |= 32
            candidates.append({"box":[l,t,l+w,t+h],"pixels":int(selected.sum()),"reason":"repeated_fabric"})
        # An elongated legwear section that follows a knee and spans a
        # distinct portion of the calf is not a tiny badge, garter or clasp.
        for side in ("left","right"):
            knee=joints.get(side+"_knee",{})
            ankle=joints.get(side+"_ankle",{})
            if any(j.get("status")!="projected" for j in (knee,ankle)):
                continue
            x0,y0=knee["xy"]; x1,y1=ankle["xy"]
            span=math.hypot(x1-x0,y1-y0)
            if not (span>.5*scale and h>.35*span and h>1.22*w and n>.43*w*h and t<=y0+.24*span and t+h>=y0-.15*span):
                continue
            rx,ry= np.nonzero(region)[::-1]
            distance=np.abs((rx+l-x0)*(y1-y0)-(ry+t-y0)*(x1-x0))/span
            if np.median(distance)<.18*span and np.median(chroma[sl][region])<20:
                cls[sl][region]=CLOTH
                flags[sl][region]|=8
                candidates.append({"box":[l,t,l+w,t+h],"pixels":int(n),"reason":"legwear_at_knee"})
                break
    return candidates


def textured_pins(cls,lab,flags,geo):
    # Complex branching dark strokes on a small closed host are stronger evidence
    # of a clasp or brooch than one broad dark stripe on a lock of hair.
    if not geo:
        return []
    w=geo["w"]
    y,x=np.ogrid[:cls.shape[0],:cls.shape[1]]
    head=(np.abs(x-geo["cx"])<1.05*w) & (y<geo["cy"]-.49*w) & (y>=geo["cy"]-2.05*w)
    hair=(cls==HAIR)&head
    if not hair.any():
        return []
    lum=lab[...,0]
    dark=cv2.morphologyEx(lum,cv2.MORPH_BLACKHAT,disc(max(2,.026*w)))
    high=(dark>34) & hair
    span=max(5,round(.07*w))
    density=cv2.boxFilter(high.astype(np.float32),-1,(2*span+1,)*2)
    smooth=cv2.GaussianBlur(lum,(3,3),.7)
    dx,dy=(cv2.Sobel(smooth,cv2.CV_32F,i,j) for i,j in ((1,0),(0,1)))
    xx,yy,xy=(cv2.boxFilter(v,-1,(2*span+1,)*2) for v in (dx*dx,dy*dy,dx*dy))
    varied=np.hypot(xx-yy,2*xy)<.68*(xx+yy)
    # Keep the strongest core of a pin separate from a connecting chain.
    # A long chain alone is not a rigid, compact ornament.
    support=hair & (density>.285) & varied
    mask=cv2.morphologyEx(support.astype(np.uint8),cv2.MORPH_CLOSE,disc(w*.023))
    records=[]
    for sl,local,(l,t,a,b,n) in segments(mask,max(10,w*w*.006)):
        if min(a,b)<.09*w or max(a,b)>.53*w or n>.15*w*w:
            continue
        flags[sl][local]|=16
        valid = n>=.012*w*w and np.mean(density[sl][local])>.31 and n>.25*a*b
        if valid:
            hull=np.zeros_like(local,dtype=np.uint8)
            cv2.fillConvexPoly(hull,cv2.convexHull(cv2.findNonZero(np.uint8(local))),1)
            use=(hull!=0) & hair[sl]
            cls[sl][use]=ACC
            flags[sl][use]|=16
        records.append({"box":[l,t,l+a,t+b],"status":"candidate" if valid else "abstain",
                        "reason":"compact multidirectional strokes within hair","pixels":int(n)})
    return records


def visible_wrist(cls,det,geo):
    # A projected wrist can fall on a cuff. Require nearby hand pixels on the
    # distal side and an intact arm chain. Never promote a purely inferred joint.
    notes=[]
    joints=det["pose"]["joints"]
    scale=geo["w"] if geo else min(cls.shape)*.14
    for side in ("left","right"):
        wrist=joints.get(side+"_wrist",{})
        elbow=joints.get(side+"_elbow",{})
        if wrist.get("status")!="occluded" or elbow.get("status")!="projected":
            continue
        x,y=wrist["xy"]; ex,ey=elbow["xy"]
        radius=int(max(4,round(.135*scale)))
        yy,xx=np.ogrid[:cls.shape[0],:cls.shape[1]]
        inside=(xx-x)**2+(yy-y)**2<=radius**2
        distal=inside & ((xx-x)*(x-ex)+(yy-y)*(y-ey)>0)
        if not distal.any() or not (0<=y<cls.shape[0] and 0<=x<cls.shape[1]):
            continue
        near=(cls==ARM)&distal
        fraction=float(near.sum()/distal.sum())
        source=int(cls[y,x])
        spread=wrist.get("spread_p90_px",1e6)
        cuff=(wrist.get("under")=="sleeve" and source==CLOTH and spread<radius*.25
              and fraction>1/3 and (cls[inside]==ARM).mean()>.15)
        supported=(source in (ARM,CLOTH) and (fraction>.42 or cuff) and spread<radius
                   and np.count_nonzero(near)>12 and wrist.get("source")!="upper_body")
        notes.append({"joint":side+"_wrist","distal_arm_fraction":round(fraction,4),
                      "radius":radius,"stable_cuff":bool(cuff),"supported":bool(supported)})
        if supported:
            wrist.update(status="projected",prior_status="occluded",reason="projection at cuff with distal hand support")
    return notes


def material_index(cls, rgb, paint, flags, vote, depth, grid, names):
    # Keep the region IDs consistent with ANY reclassification. Small connected
    # pieces stay available; background never receives an ID.
    ids=np.zeros(cls.shape,np.uint16)
    records=[]
    img=np.uint8(np.rint(.64*rgb + .36*COLORS[cls]))
    img[cls==0]=241
    for kind in range(1,UNKNOWN):
        for sl,mask,(x,y,w,h,n) in segments(cls==kind,1):
            if n<max(4,round(.000004*cls.size)):
                cls[sl][mask]=UNKNOWN
                flags[sl][mask]|=1
                continue
            number=len(records)+1
            require(number<=65535,"Too many connected regions for native ID map")
            ids[sl][mask]=number
            dist=cv2.distanceTransform(np.pad(mask.astype(np.uint8),1),cv2.DIST_L2,5)[1:-1,1:-1]
            dy,dx=map(int,np.unravel_index(dist.argmax(),dist.shape))
            base=mask & (paint[sl]==1)
            samples=rgb[sl][base if base.sum()>=12 else mask]
            records.append({"id":number,"part":names[kind],"class_id":kind,"box":[x,y,x+w,y+h],
                            "anchor":[x+dx,y+dy],"grid":grid.locate(x+dx,y+dy),"pixels":n,
                            "depth":round(float(np.median(depth[sl][mask])),5),
                            "source_vote_mean":round(float(vote[sl][mask].mean())/255,4),
                            "median_rgb":np.rint(np.median(samples,axis=0)).astype(int).tolist(),
                            "base_samples":int(base.sum())})
    out=Image.fromarray(img)
    draw=ImageDraw.Draw(out)
    textsize=max(11,round(min(cls.shape)*.015))
    font=ImageFont.load_default(size=textsize)
    occupied=[]
    for row in sorted(records,key=lambda r:-r["pixels"]):
        if row["pixels"]<max(25,cls.size*.00025):
            continue
        x,y=row["anchor"]
        text=f'{row["id"]} {row["part"]}'
        width=round(font.getlength(text))+10
        x=max(0,min(x-width//2,grid.width-width)); y=max(0,min(y-textsize//2,grid.height-textsize-9))
        r,b=x+width,y+textsize+8
        if any(l<r and t<b and x<right and y<bottom for l,t,right,bottom in occupied):
            continue
        draw.rounded_rectangle((x,y,r,b),radius=4,fill="#172635")
        draw.text((x+5,y+2),text,font=font,fill="white")
        occupied.append((x,y,r,b))
    return ids,records,out


def structural(rgb,cls,paint,ids,parts,depth,det,grid,preview,dest,flags,flat):
    import lock_flow,hair_surface,fold_study,form_pose
    image=rgb.astype(np.float32)/255
    ink=(paint==4).astype(np.float32)
    names={r["id"]:{"cloth":"dress","accessory":"ornament","shoe":"boot"}.get(r["part"],r["part"]) for r in parts}
    # Rebuild the dependent stride/ownership maps instead of attaching old track
    # numbers to new semantic labels. Missing boundaries produce abstentions.
    macro=cel.coherent_locks(rgb,ids,names,grid,flat["cut"]) if flat else None
    locks,tracks=macro if macro else lock_flow.trace_locks(image,ids,names,grid,profiles=True)
    lock_flow.complete_sections(locks,tracks,ids,ink,depth)
    weave=lock_flow.crossing_guard(image,locks,tracks)
    contacts,dividers=hair_surface.boundaries(locks,tracks,depth,ink,grid)
    if macro:
        cel.edge_order(tracks,contacts)
    reasons={"uncertain":"weak local continuity or insufficient inward depth",
             "continuous":"continuous surface; no front/back break",
             "divider":"ink boundary alone cannot establish ownership",
             "crossing":"geometric crossing but no supported front surface"}
    for track in tracks:
        length=max(1.,track.get("arc_length",0))
        track["support"]="narrow_track" if length>1.7*track["median_width"] else "broad_mass"
        track["order_scope"]="nearest visible contacts only"
    for row in contacts:
        row["status"]="candidate" if row["order"]=="occluded" else "abstain"
        row["reason"]=row.get("cue",reasons.get(row["order"],"relative-depth gap at visible contact; not independent truth"))
    flags[((weave!=0)|dividers)&(cls==HAIR)]|=64
    flags[(cls==HAIR)&(locks==0)&(paint==4)]|=64
    save_image(dest/"locks_id.png",locks)
    save_image(dest/"dividers.png",dividers)
    lock_flow.preview(preview,locks,tracks).save(dest/"locks.png")
    hair_surface.preview(preview,locks,contacts).save(dest/"order.png")

    pins=fold_study.anchors(det["pose"]["joints"],{})
    folds=fold_study.folds(image,ids,names,depth,ink,pins,grid)
    fold_ids=np.zeros_like(ids)
    for row in sorted(folds,key=lambda r:r["length_px"]):
        if row["kind"]=="unknown":
            row["status"]="abstain"
            row["reason"]="no matching support geometry"
            continue
        row["status"]="candidate"
        cv2.line(fold_ids,tuple(row["start"]),tuple(row["end"]),int(row["id"]),max(1,round(min(cls.shape)/530)))
    fold_ids[cls!=CLOTH]=0
    save_image(dest/"folds_id.png",fold_ids)
    fold_study.preview(preview,folds,pins).save(dest/"folds.png")
    form_pose.pose_preview(preview,det["pose"]).save(dest/"pose.png")
    portrait=preview.copy(); draw=ImageDraw.Draw(portrait)
    for eye in det["eyes"]:
        l,t,r,b=eye["box"]
        draw.rectangle((l,t,r-1,b-1),outline="#a7460a" if eye["closed_or_narrow"] else "#017c77",width=2)
    portrait.save(dest/"eyes.png")
    det.update(tracks=tracks,contacts=contacts,folds=folds,pins=pins)
    return {
        "hair":{"hair_pixels":int((cls==HAIR).sum()),"tracked_pixels":int(np.count_nonzero(locks)),
                "not_tracked_reason":"A gap, fork, narrow island or weak colour support ends a track."},
        "order":{"supported":sum(r["status"]=="candidate" for r in contacts),"total_contacts":len(contacts),
                 "reason":"No ordering for disjoint tracks; relative depth needs two visible banks."},
        "folds":{"supported":sum(r["status"]=="candidate" for r in folds),"total":len(folds),
                 "reason":"Unknown stroke relations are not treated as accepted folds."},
        "eyes":{"windows":len(det["eyes"]),"scope":"Visible eye-window candidates only. No pupil or expression verification."},
        "pose":{"states":dict(Counter(j["status"] for j in det["pose"]["joints"].values())),
                "scope":"Projected positions only; occluded and inferred joints require review."}}


def result(source,cache,dest,base):
    from studio_grid import Grid
    dest.mkdir()
    det=json_read(cache/"detection.json")
    original=det["summary"]
    require(digest(source)==original["source_sha256"],"Input changed")
    with Image.open(source) as im:
        master=im.convert("RGBA")
    preview=Image.new("RGB", master.size, "#eeeeee")
    preview.paste(master,mask=master.getchannel("A"))
    grid=Grid(*master.size)
    rgb=np.array(preview)
    alpha=np.asarray(master.getchannel("A"))
    cls=raster(cache/"classes.png")
    visible=raster(cache/"visible.png")>0
    vote=raster(cache/"vote_strength.png")
    depth16=raster(cache/"depth.png").astype(np.uint16)
    depth=depth16.astype(np.float32)/65535
    paint=raster(cache/"paint_id.png")
    require(cls.shape==alpha.shape==depth.shape==paint.shape==visible.shape==vote.shape,"Non-native source map")
    raw_cls=cls.copy()
    flags=np.zeros_like(cls)
    flags[visible & ((vote<round(.76*255))|(cls==UNKNOWN))]|=1
    lab=cv2.cvtColor(rgb,cv2.COLOR_RGB2LAB)
    geo=face_geometry(cls,det)
    edits={}
    flat=cel.palette(rgb,lab,visible,paint==4)
    edits["jaw"]=jaw_material(cls,lab,flags,geo)
    if flat and geo:
        edits["cel"]=cel.refine(cls,lab,paint,flat,geo,det,flags)
    else:
        edits["garment"]=repeating_fabric(cls,lab,flags,det,geo)
        edits["head_details"]=textured_pins(cls,lab,flags,geo)
    for joint in det["pose"]["joints"].values():
        if joint.get("source")=="visible_leg_axis":
            joint["cell"]=grid.locate(*joint["xy"])
    edits["wrist"]=visible_wrist(cls,det,geo)
    cls[~visible]=BG
    radius=max(1,round(min(cls.shape)*.002))
    edge=cv2.morphologyEx(cls,cv2.MORPH_GRADIENT,disc(radius))!=0
    flags[(edge|(alpha<245))&visible] |= 2
    flags[(cls==ACC)&dilate(cls!=ACC,max(2,round(min(cls.shape)*.005)))] |=16
    flags[(cls!=raw_cls)&visible]|=8
    # Mark geometric disagreement separately on an inferred part; never
    # reinterpret the parser's raw agreement as a score for the new label.
    ids,parts,chart=material_index(cls,rgb,paint,flags,vote,depth,grid,base.TAXONOMY)
    chart.save(dest/"parts.png")
    coverage=structural(rgb,cls,paint,ids,parts,depth,det,grid,preview,dest,flags,flat)
    flags[~visible]=0
    uncertain=flags!=0
    for part in parts:
        x,y,r,b=part["box"]
        keep=ids[y:b,x:r]==part["id"]
        part["uncertain_pixels"]=int((uncertain[y:b,x:r]&keep).sum())
        part["status"]="review" if part["uncertain_pixels"]>part["pixels"]*.33 else "candidate"
    det["parts"]=parts
    status={"shape":geo, "mode":"flat contour" if flat and geo else "continuous illustration",
            "analyses":edits, "coverage":coverage,
            "risk_bits":{str(k):{"reason":v,"pixels":int(((flags&k)!=0).sum())} for k,v in RISK.items()},
            "paint":{"scope":"estimated, not the original artist layers; bands and gradients can be ambiguous",
                     "disposition":"candidate only","base_rgb":"median under base-labelled pixels, otherwise median over the entire part"}}
    det["evidence"]=status
    meta=dict(original)
    meta.update({"class_pixels":{k:int((cls==i).sum()) for i,k in enumerate(base.TAXONOMY)},
                 "parts":len(parts),"lock_segments":len(det["tracks"]),
                 "unassigned_visible_pixels":int(((cls==UNKNOWN)&visible).sum()),
                 "uncertain_pixels":int(uncertain.sum()),"changed_pixels":int((raw_cls!=cls).sum()),
                 "joints":dict(Counter(r["status"] for r in det["pose"]["joints"].values())),
                 "fold_edges":dict(Counter(r["kind"] for r in det["folds"])),
                 "contact_candidates":dict(Counter(r["order"] for r in det["contacts"])),
                 "paint_pixels":{k:int((paint==i).sum()) for i,k in enumerate(PAINT)}})
    det["summary"]=meta
    base.save(dest/"detection.json",det)
    review=rgb.copy()
    review[uncertain]=np.uint8(.51*rgb[uncertain]+.49*np.array([253,87,24]))
    for name,data in (("visible",visible),("parts_id",ids),("classes",cls),("vote_strength",vote),
                      ("depth",depth16),("paint_id",paint),("uncertain",uncertain),("risk_bits",flags),
                      ("review",review),("changed",raw_cls!=cls),("material",COLORS[cls]),
                      ("paint",np.uint8([[241,242,244],[255,223,163],[70,113,163],[255,255,255],[43,33,56]])[paint])):
        save_image(dest/(name+".png"),data)
    require(digest(source)==meta["source_sha256"],"Changed source during extraction")
    return meta


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo",required=True,type=Path)
    ap.add_argument("--out",required=True,type=Path)
    ap.add_argument("--cache",type=Path,help="Optional v14 extractor cache, matched to original image and public digest")
    ap.add_argument("--cache-sha")
    ap.add_argument("inputs",nargs="+",type=Path)
    a=ap.parse_args()
    require(bool(a.cache)==bool(a.cache_sha),"Supply both --cache and --cache-sha or neither")
    repo=a.repo.resolve(strict=True)
    base=configure(repo)
    sources=source_names(a.inputs)
    out=new_destination(a.out)
    code={p.name:digest(p) for p in (HERE/"read.py",HERE/"cel.py",HERE/"extract.py",HERE.parent/"anime-art-coach-v15-stage1"/"predict.py")}
    if a.cache:
        cache=a.cache.resolve(strict=True)
        raw=validate_cache(cache,a.cache_sha,sources)
    else:
        cache=new_destination(out.with_name(out.name+"-raw"))
        raw=extract(repo,cache,sources,base)
    out.mkdir()
    predictions={}
    for name,source in sources.items():
        print("Reading",name,flush=True)
        predictions[name]=result(source,cache/name,out/name,base)
    files={str(p.relative_to(out)):digest(p) for p in sorted(out.rglob("*")) if p.is_file()}
    manifest={**base.PROTOCOL,"revision":"v15-native-read","source_commit":raw["source_commit"],
              "predictor_sha256":code["read.py"],"code_sha256":code,"runtime":raw["runtime"],
              "paint_rule":"v14 estimates plus repeated dark outline and relative fill contrasts on flat plates",
              "uncertainty":"risk_bits.png is a bit field, not a probability. Any nonzero value is marked in uncertain.png.",
              "risk_bits":{str(k):v for k,v in RISK.items()},"weights_sha256":raw["weights_sha256"],
              "cache_sha256":digest(cache/"manifest.json"),"predictions":predictions,"files":files,
              "generated_utc":datetime.now(timezone.utc).isoformat()}
    base.save(out/"manifest.json",manifest)
    print("Frozen prediction manifest SHA-256:",digest(out/"manifest.json"),flush=True)


if __name__=="__main__":
    main()

