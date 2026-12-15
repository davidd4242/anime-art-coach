#!/usr/bin/env python3
"""Local, conservative red-hair white-mark localization and repair."""
import argparse
import hashlib
import json
import math
import re
from contextlib import contextmanager
from pathlib import Path
import shutil
import tempfile

import cv2
import numpy as np
from PIL import Image, ImageDraw

VERSION = 2


def digest(path):
    with Path(path).open("rb") as fd:
        return hashlib.file_digest(fd, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def load_image(path, source=False):
    with Image.open(path) as image:
        if image.is_animated or (source and image.format != "PNG"):
            raise ValueError("Use a single-frame PNG for the original")
        if image.getexif().get(274, 1) != 1:
            raise ValueError("Normalize image orientation first")
        if image.width * image.height > (25_000_000 if source else 4_000_000):
            raise ValueError("Image exceeds this tool's pixel limit")
        return np.array(image.convert("RGBA")), image.info.get("icc_profile")


@contextmanager
def new_bundle(destination):
    if destination.exists() or destination.is_symlink():
        raise ValueError("Output already exists; choose a fresh directory")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".coach-", dir=destination.parent))
    try:
        yield temporary
        if destination.exists() or destination.is_symlink():
            raise ValueError("Output already exists")
        temporary.rename(destination)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def flat(data, matte):
    aa = data[:, :, 3:4].astype(np.uint16)
    return ((data[:, :, :3].astype(np.uint16) * aa + matte * (255 - aa) + 127) // 255).astype(np.uint8)


def circle_mapper(metadata, width, height):
    x0, y0, x1, y1 = map(float, metadata["view_box"])
    vw, vh = map(float, metadata["view_size"])
    cx, cy, rx, ry = [float(metadata[key]) for key in ("cx", "cy", "rx", "ry")]
    if not np.isfinite([x0,y0,x1,y1,vw,vh,cx,cy,rx,ry]).all():
        raise ValueError("Nonfinite circle coordinates")
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height
            and vw > 0 and vh > 0 and 0 <= cx < vw and 0 <= cy < vh
            and 0 < rx <= vw and 0 < ry <= vh):
        raise ValueError("Circle or screenshot crop is out of bounds")
    sx, sy = (x1 - x0) / vw, (y1 - y0) / vh
    return [x0+(cx+0.5)*sx-0.5, y0+(cy+0.5)*sy-0.5, rx*sx, ry*sy]


def screenshot_box(source, screenshot):
    """Estimate a pure translation and isotropic resize; the best location must be unique."""
    h, w = source.shape[:2]
    sh, sw = screenshot.shape[:2]
    if min(sh, sw) < 18:
        return None
    # Track alpha too when screenshot has transparency; otherwise test common mattes.
    transparent = (screenshot[:, :, 3] < 250).any()
    input_has_alpha = (source[:, :, 3] < 250).any()
    modes = [238] if transparent or not input_has_alpha else [238, 255, 0]
    analyses = [(flat(source, bg), flat(screenshot, bg)) for bg in modes]
    if max(float(np.std(shot.astype(np.float32), axis=(0, 1)).max()) for _, shot in analyses) < 12:
        return None
    shrink = min(1., 820 / max(h, w))
    rw, rh = round(w*shrink), round(h*shrink)
    if min(rw, rh) < 12:
        return None
    rw_ratio, rh_ratio = rw/w, rh/h
    proposed = []
    scales = sorted(set([1., .25, .33333, .5, .66667, .75, 1.25, 1.5, 2., 2.5, 3., 4.] +
                        [float(s) for s in np.geomspace(.25,4,45)]))
    for idx, (base, shot) in enumerate(analyses):
        small = cv2.resize(base, (rw, rh), interpolation=cv2.INTER_AREA)
        # Grayscale correlation proposes candidates; RGB residual below rejects visual aliases.
        sg = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
        tg = cv2.cvtColor(shot, cv2.COLOR_RGB2GRAY)
        for scale in scales:
            tw, th = round(sw*scale*rw_ratio), round(sh*scale*rh_ratio)
            if min(tw, th) < 10 or tw > rw or th > rh:
                continue
            temp = cv2.resize(tg,(tw,th),interpolation=cv2.INTER_AREA if tw<sw else cv2.INTER_LINEAR)
            if temp.std() < 8.:
                continue
            scores = cv2.matchTemplate(sg, temp, cv2.TM_CCOEFF_NORMED)
            for _ in range(2):
                _, val, _, (x,y) = cv2.minMaxLoc(scores)
                if val < .65:
                    break
                proposed.append((val, idx, x/rw_ratio, y/rh_ratio, scale))
                scores[max(0,y-th//5):y+th//5+1,max(0,x-tw//5):x+tw//5+1] = -1.
    if not proposed:
        return None
    # Refine the best multiscale locations at native resolution and compare their RGB error.
    representatives=[]
    for _, idx, x, y, scale in sorted(proposed, reverse=True):
        cx,cy=x+sw*scale*.5,y+sh*scale*.5
        if any(idx==prior[0] and abs(cx-prior[1])<max(3,sw*scale*.09)
               and abs(cy-prior[2])<max(3,sh*scale*.09) for prior in representatives):
            continue
        representatives.append((idx,cx,cy,x,y,scale))
        if len(representatives) == 12:
            break
    refined=[]
    for idx, _, _, x,y,scale in representatives:
        base, shot = analyses[idx]
        for tmp_scale in np.unique([scale*k for k in (.965,.98,.99,1,1.01,1.02,1.035)]):
            tw, th=round(sw*tmp_scale),round(sh*tmp_scale)
            if min(tw,th)<12 or tw>w or th>h:
                continue
            pad=max(4, round(.06*max(tw,th)))
            l,t=max(0,round(x)-pad),max(0,round(y)-pad)
            r,b=min(w,round(x)+tw+pad),min(h,round(y)+th+pad)
            if r-l<tw or b-t<th:
                continue
            temp=cv2.resize(shot,(tw,th),interpolation=cv2.INTER_AREA if tw<sw else cv2.INTER_LINEAR)
            scores=cv2.matchTemplate(base[t:b,l:r],temp,cv2.TM_SQDIFF)
            _,_,(u,v),_=cv2.minMaxLoc(scores)
            l2,t2=l+u,t+v
            err=float(np.abs(base[t2:t2+th,l2:l2+tw].astype(np.int16)-temp).mean())
            refined.append((err,[l2,t2,l2+tw,t2+th]))
    if not refined:
        return None
    err, box=min(refined)
    if err > 6:
        return None
    x0,y0,x1,y1=box
    for err2,(a,b,c,d) in refined:
        intersection=max(0,min(c,x1)-max(a,x0))*max(0,min(d,y1)-max(b,y0))
        union=(x1-x0)*(y1-y0)+(c-a)*(d-b)-intersection
        if intersection/union < .55 and err2 <= err+2.5:
            return None
    return {"box":box,"mean_rgb_error":round(err,3)}


def supported(instruction):
    s=instruction.casefold()
    red=any(x in s for x in ("紅髮","红发","紅发","红髮","紅色頭髮","红色头发","red hair"))
    white=any(x in s for x in ("白線","白线","白痕","白色線","白色线","white line","white streak","white mark","white scratch"))
    remove=any(x in s for x in ("去掉","移除","去除","擦掉","清掉","刪除","删除","remove","erase"))
    if not (red and white and remove):
        return False
    clauses=re.split(r"[，,；;。.!！\n]",s)
    preserve=("保留","保護","保护","不要","勿","keep","preserve","protect","do not","don't","without")
    actions=("去掉","移除","去除","擦掉","清掉","刪除","删除","remove","erase",
             "修復","修复","替換","替换","加上","更換","更换","replace","repaint","add")
    targets=("白線","白线","白痕","白色線","白色线","white line","white streak","white mark","white scratch")
    primary=[]
    for clause in clauses:
        c=clause.strip()
        if not c:
            continue
        if c.startswith(preserve):
            continue
        stop=min((c.find(word) for word in preserve if c.find(word)>=0), default=len(c))
        c=c[:stop]
        used = [word for word in actions if word in c]
        if used:
            if len(used)!=1 or used[0] not in actions[:9] or not any(word in c for word in targets):
                return False
            if re.search(r"(和|以及|同時|同时|及其|與|与| and | as well as )",c):
                return False
            primary.append(c)
    return len(primary)==1


def scope_side(instruction):
    if any(x in instruction.casefold() for x in ("畫面左","画面左","image-left","left side of the image","screen left","left of the image")):
        return "left"
    if any(x in instruction.casefold() for x in ("畫面右","画面右","image-right","right side of the image","screen right","right of the image")):
        return "right"
    return None


def red_pixels(data):
    r,g,b=np.moveaxis(data[:,:,:3].astype(np.int16),2,0)
    return (r>=56)&(r>=g+22)&(r>=b+13)&(data[:,:,3]==255)


def nearby_support(data, member, box, radius):
    x,y,w,h=box
    l,t,r,b=max(0,x-radius),max(0,y-radius),min(data.shape[1],x+w+radius),min(data.shape[0],y+h+radius)
    local=np.zeros((b-t,r-l), np.uint8)
    local[y-t:y+h-t,x-l:x+w-l]=member
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*radius+1,2*radius+1))
    ring=(cv2.dilate(local,kernel)>0)&(local==0)
    return float(red_pixels(data[t:b,l:r])[ring].mean()) if ring.any() else 0.


def feather_pixels(data, labels, label, box, breadth):
    """Grow a white seed only into adjoining pixels on a red-to-white blend line."""
    x,y,w,h=box
    ih,iw=data.shape[:2]
    spread=min(3,max(1,math.ceil(breadth*.45)))
    pad=spread+6
    l,t,r,b=max(0,x-pad),max(0,y-pad),min(iw,x+w+pad),min(ih,y+h+pad)
    ids=labels[t:b,l:r]
    core=ids==label
    tile=data[t:b,l:r]
    rgb=tile[:,:,:3].astype(np.float32)
    dist=cv2.distanceTransform((~core).astype(np.uint8),cv2.DIST_L2,5)
    red=red_pixels(tile)
    near=(dist>0)&(dist<=spread+.45)&(ids==0)&(tile[:,:,3]==255)
    white=np.median(rgb[core],axis=0)
    fringe=np.zeros(core.shape,bool)
    for yy,xx in zip(*np.where(near)):
        yl,xl=max(0,yy-5),max(0,xx-5)
        yr,xr=min(core.shape[0],yy+6),min(core.shape[1],xx+6)
        d=dist[yl:yr,xl:xr]
        donors=rgb[yl:yr,xl:xr][red[yl:yr,xl:xr] & (d>spread+.7)]
        if len(donors)<7:
            continue
        base=np.median(donors,axis=0)
        if np.max(np.percentile(donors,75,axis=0)-np.percentile(donors,25,axis=0))>24:
            continue
        delta=white-base
        norm=float(delta@delta)
        if norm<1600:
            continue
        observed=rgb[yy,xx]-base
        f=float((observed@delta)/norm)
        if .018<=f<=1.03 and max(abs(observed-f*delta))<=max(4.,.075*float(observed.max())):
            fringe[yy,xx]=True
    _,reg=cv2.connectedComponents((core|fringe).astype(np.uint8),connectivity=8)
    component=reg==reg[np.where(core)[0][0],np.where(core)[1][0]]
    yy,xx=np.where(component)
    return yy+t,xx+l,int(fringe[component].sum())


def read_analysis(path, source_hash, shape):
    report=read(path/"detection.json")
    meta=report.get("metadata") or report.get("summary") or report.get("meta") or report
    if meta.get("source_sha256")!=source_hash or meta.get("size")!=[shape[1],shape[0]]:
        raise ValueError("Stage 1 output belongs to a different source")
    with Image.open(path/"classes.png") as a:
        classes=np.array(a)
    with Image.open(path/"uncertain.png") as b:
        unsure=np.array(b)
    if classes.shape!=shape or unsure.shape!=shape:
        raise ValueError("Stage 1 maps are not in native coordinates")
    return (classes==1)&(unsure==0), digest(path/"classes.png"), digest(path/"uncertain.png")


def find_marks(data, instruction, hint=None, circle=None, usable_hair=None):
    h,w = data.shape[:2]
    rgb=data[:,:,:3].astype(np.int16)
    hi=rgb.max(2)
    lo=rgb.min(2)
    # Disconnected, near-white strokes only. Similar intentional marks remain candidates.
    white=(lo>=186)&(hi>=215)&(hi-lo<=53)&(data[:,:,3]==255)
    n, labels, stats,_=cv2.connectedComponentsWithStats(white.astype(np.uint8),connectivity=8)
    side=scope_side(instruction)
    max_span=min(340,max(24,round(min(h,w)*.21)))
    results=[]
    for i in range(1,n):
        x,y,ww,hh,count=map(int,stats[i])
        if not (7<=count<=max(450,.002*h*w) and 8<=max(ww,hh)<=max_span
                and x>0 and y>0 and x+ww<w and y+hh<h):
            continue
        tile=labels[y:y+hh,x:x+ww]==i
        ys,xs=np.where(tile)
        xy=np.column_stack((xs,ys)).astype(np.float32)
        (_, _),(a,b),_=cv2.minAreaRect(xy)
        if max(a,b)+1 < 2.15*(min(a,b)+1):
            continue
        radius=min(8,max(2,math.ceil((min(a,b)+1)*.85)))
        support=nearby_support(data,tile,(x,y,ww,hh),radius)
        if support < .72:
            continue
        ay,ax,feather=feather_pixels(data,labels,i,(x,y,ww,hh),min(a,b)+1)
        if side=="left" and float(np.median(ax))>=w/2:
            continue
        if side=="right" and float(np.median(ax))<w/2:
            continue
        if hint is not None:
            l,t,r,b=hint
            if np.mean((ax>=l)&(ax<r)&(ay>=t)&(ay<b)) < .90:
                continue
        if circle is not None:
            cx,cy,rx,ry=circle
            if np.mean(((ax-cx)/rx)**2+((ay-cy)/ry)**2 <= 1.) < .9:
                continue
        detail={"box":[int(ax.min()),int(ay.min()),int(ax.max())+1,int(ay.max())+1],
                "pixels":int(ax.size),"white_seed_pixels":count,"feather_pixels":feather,
                "opaque_red_neighbour_fraction":round(support,3)}
        if usable_hair is not None:
            l,t,r,b=max(0,x-radius),max(0,y-radius),min(w,x+ww+radius),min(h,y+hh+radius)
            area=np.zeros((b-t,r-l),np.uint8)
            area[ay-t,ax-l]=1
            ring=(cv2.dilate(area,np.ones((2*radius+1,2*radius+1),np.uint8))>0)&(area==0)
            hair_fraction=float(usable_hair[t:b,l:r][ring].mean())
            if hair_fraction<.68:
                continue
            detail["accepted_hair_context_fraction"]=round(hair_fraction,3)
        results.append((detail,ay,ax))
    results.sort(key=lambda e:(e[0]["box"][0],e[0]["box"][1]))
    for i,(row,_,_) in enumerate(results,1):
        row["id"]=i
    return results


def protect_condition(instruction):
    s=instruction.casefold()
    return re.search(r"(如果|若|如|倘|if|unless|when).{0,65}(?:相連|相连|連在|连在|重疊|重叠|碰到|接觸|接触|touch|overlap|connect|intersect|attached)",s) is not None


def locate(source, out, instruction, screenshot, circle_file, choice, analysis=None, confirm_preview=None):
    data,_=load_image(source,True)
    height,width=data.shape[:2]
    record={"version":VERSION,"source_sha256":digest(source),"size":[width,height],
            "instruction":instruction,"scope_side":scope_side(instruction),"candidates":[],
            "selected":None,"mask_sha256":None,"context":None,
            "protection":"All pixels outside the selected isolated mark; preserve the original RGBA alpha everywhere."}
    candidates=[]
    usable_hair=None
    if analysis is not None:
        usable_hair,classes_sha,uncertain_sha=read_analysis(analysis,record["source_sha256"],(height,width))
        record["stage1_context"]={"classes_sha256":classes_sha,"uncertain_sha256":uncertain_sha,
                                  "rule":"veto candidates without sufficient accepted hair nearby; not a repair guarantee"}
    if not supported(instruction):
        record.update(status="unsupported",reason="Only a request to remove a narrow isolated white line on red hair is supported.")
    else:
        hint=screenshot_box(data,load_image(screenshot)[0]) if screenshot else None
        circle_data=read(circle_file) if circle_file else None
        if circle_data is not None and circle_data.get("original_sha256",record["source_sha256"])!=record["source_sha256"]:
            raise ValueError("The annotated screenshot was registered to a different original")
        circle=circle_mapper(circle_data,width,height) if circle_data is not None else None
        record["screenshot_registration"]=hint
        record["circle_native"]=circle
        if screenshot and not hint:
            record.update(status="no_match",reason="Screenshot could not be aligned uniquely; no fallback to text-only editing.")
        else:
            candidates=find_marks(data,instruction,hint["box"] if hint else None,circle,usable_hair)
            record["candidates"]=[row for row,_,_ in candidates]
            if not candidates:
                record.update(status="no_match",reason="No isolated white stroke with enough opaque red surround in the specified area.")
            elif protect_condition(instruction):
                record.update(status="needs_review",reason="Cannot tell if this stroke touches an intentional detail. Keep all pixels unchanged pending a new unambiguous instruction.")
            elif len(candidates)>1 and choice is None:
                record.update(status="ambiguous",reason="Inspect numbered candidates before authorizing exactly one.")
            elif screenshot is None and circle is None and choice is None:
                record.update(status="needs_review",reason="A bright stroke can be an intentional highlight. Text-only results are previews; confirm the numbered candidate.")
            else:
                if choice is not None:
                    if not 1<=choice<=len(candidates) or confirm_preview is None:
                        raise ValueError("Pass --select and --confirm-preview using a matching numbered preview")
                    identity_path=confirm_preview/"localization.json"
                    confirmed=read(identity_path)
                    if confirmed.get("version")!=VERSION or confirmed.get("status") not in ("needs_review","ambiguous"):
                        raise ValueError("Confirmation must refer to a version 2 preview awaiting a decision")
                    keys=("source_sha256","size","instruction","candidates","stage1_context",
                          "screenshot_registration","circle_native")
                    if any(confirmed.get(key)!=record.get(key) for key in keys):
                        raise ValueError("Original, instruction, evidence or numbered candidates changed since preview")
                    record["confirmed_preview_sha256"]=digest(identity_path)
                record.update(status="ready",selected=choice or 1,reason=None)
    with new_bundle(out) as p:
        preview=Image.fromarray(flat(data,238))
        draw=ImageDraw.Draw(preview)
        for row,_,_ in candidates:
            l,t,r,b=row["box"]
            draw.rectangle((l-2,t-2,r+1,b+1),outline=(24,244,213),width=max(1,min(5,width//280)))
            draw.rectangle((l,max(0,t-15),l+15,max(13,t-1)),fill=(10,30,38))
            draw.text((l+2,max(0,t-15)),str(row["id"]),fill=(255,255,255))
        preview.save(p/"preview.png")
        if record["selected"] is not None:
            row,yy,xx=candidates[record["selected"]-1]
            allowed=np.zeros((height,width),np.uint8)
            allowed[yy,xx]=255
            Image.fromarray(allowed).save(p/"allowed.png")
            l,t,r,b=row["box"]
            ex,ey=math.ceil((r-l)*.25),math.ceil((b-t)*.25)
            record["context"]=[max(0,l-ex),max(0,t-ey),min(width,r+ex),min(height,b+ey)]
            record["mask_sha256"]=digest(p/"allowed.png")
        save_json(p/"localization.json",record)
    return record

def binary_mask(path, shape):
    with Image.open(path) as image:
        a=np.array(image)
    if a.shape!=shape or not np.all((a==0)|(a==255)):
        raise ValueError("Expected native-size binary grayscale mask")
    return a==255


def fill_using_neighbours(tile, selected):
    """Interpolate from opposite same-colour supports inside the 25% context."""
    red=red_pixels(tile)&~selected
    result=tile.copy()
    h,w=selected.shape
    directions=[(1,0),(0,1),(1,1),(1,-1),(2,1),(1,2),(2,-1),(1,-2)]
    for y,x in zip(*np.where(selected)):
        fits=[]
        for dx,dy in directions:
            pair=[]
            for sign in (-1,1):
                for step in range(1,16):
                    px,py=x+dx*step*sign,y+dy*step*sign
                    if not (0<=px<w and 0<=py<h):
                        break
                    if selected[py,px]:
                        continue
                    if red[py,px]:
                        pair.append((step,tile[py,px,:3].astype(np.float64)))
                    break  # Never cross an intentional non-red pixel to find a donor.
            if len(pair)==2:
                (a,c1),(b,c2)=pair
                contrast=float(np.linalg.norm(c1-c2))
                if contrast<=86:
                    cost=(a+b)*math.hypot(dx,dy)+contrast*.10
                    fits.append((cost,(b*c1+a*c2)/(a+b)))
        if fits:
            chosen=min(fits,key=lambda fit:fit[0])[1]
        else:
            # Subpixel endpoints sometimes have no pair on the same raster line.
            # Only use this fallback when surrounding opaque red agrees tightly.
            yl,xl=max(0,y-5),max(0,x-5)
            yr,xr=min(h,y+6),min(w,x+6)
            dy,dx=np.where(red[yl:yr,xl:xr])
            donor=tile[yl+dy,xl+dx,:3].astype(np.float64)
            if len(donor)<6 or np.max(np.ptp(donor,axis=0))>18:
                raise ValueError(f"Unsafe colour transition at patch pixel ({x},{y}): no reliable opaque red support")
            xy=np.column_stack((xl+dx-x,yl+dy-y)).astype(np.float32)
            if cv2.pointPolygonTest(cv2.convexHull(xy),(0.,0.),False)<0:
                raise ValueError(f"Unsafe colour extrapolation at patch pixel ({x},{y})")
            chosen=np.average(donor,axis=0,weights=1/np.maximum(1,np.linalg.norm(xy,axis=1))**2)
        result[y,x,:3]=np.uint8(np.rint(chosen))
    return result


def repair(source, localization, output):
    req_path=localization/"localization.json"
    req=read(req_path)
    if req.get("version")!=VERSION or req.get("status")!="ready" or not req.get("selected"):
        raise ValueError("No confirmed single target; no edit applied")
    if digest(source)!=req["source_sha256"]:
        raise ValueError("Original changed after localization")
    mask_path=localization/"allowed.png"
    if digest(mask_path)!=req["mask_sha256"]:
        raise ValueError("The allowed mask changed after localization")
    src,icc=load_image(source,True)
    if list(src.shape[1::-1])!=req["size"]:
        raise ValueError("Source dimensions do not match")
    selected=binary_mask(mask_path,src.shape[:2])
    yy,xx=np.where(selected)
    if not len(xx) or (src[yy,xx,3]!=255).any():
        raise ValueError("Empty selection or alpha boundary within the mark")
    mx,my,rx,by=int(xx.min()),int(yy.min()),int(xx.max()+1),int(yy.max()+1)
    dx,dy=math.ceil((rx-mx)*.25),math.ceil((by-my)*.25)
    l,t,r,b=req["context"]
    if [l,t,r,b]!=[max(0,mx-dx),max(0,my-dy),min(src.shape[1],rx+dx),min(src.shape[0],by+dy)]:
        raise ValueError("Required context does not match the mask")
    result=src.copy()
    tile=src[t:b,l:r]
    result[t:b,l:r]=fill_using_neighbours(tile,selected[t:b,l:r])
    changed=np.any(result!=src,axis=2)
    alpha=np.count_nonzero(result[:,:,3]!=src[:,:,3])
    outside=np.count_nonzero(changed&~selected)
    if outside or alpha or not changed.any():
        raise RuntimeError("Repair did not satisfy the writeback guard")
    with new_bundle(output) as p:
        # Retain the exact source bytes; output stays in a new bundle.
        shutil.copyfile(source,p/"original.png")
        if digest(p/"original.png")!=req["source_sha256"]:
            raise ValueError("Original changed during writeback")
        opts={"icc_profile":icc} if icc else {}
        Image.fromarray(result).save(p/"result.png",**opts)
        Image.fromarray(tile).save(p/"before.png",**opts)
        Image.fromarray(result[t:b,l:r]).save(p/"after.png",**opts)
        Image.fromarray(changed.astype(np.uint8)*255).save(p/"changes.png")
        on_disk, _=load_image(p/"result.png",True)
        if not np.array_equal(on_disk,result):
            raise RuntimeError("Output PNG pixels differ from the verified writeback")
        report={"version":VERSION,"source_sha256":req["source_sha256"],"mask_sha256":req["mask_sha256"],
                "localization_sha256":digest(req_path),"result_sha256":digest(p/"result.png"),
                "selected":req["selected"],"allowed_pixels":int(selected.sum()),
                "changed_pixels":int(changed.sum()),"outside_pixels":int(outside),
                "alpha_changed_pixels":int(alpha),"context":[l,t,r,b],
                "method":"interpolate opposing opaque red pixels, no content generation"}
        save_json(p/"writeback.json",report)
    return report


def rollback(repair_dir, restored):
    expected=read(repair_dir/"writeback.json")["source_sha256"]
    original=repair_dir/"original.png"
    if digest(original)!=expected:
        raise ValueError("Backup no longer matches the source")
    with restored.open("xb") as out:
        try:
            with original.open("rb") as src:
                shutil.copyfileobj(src,out)
            out.flush()
            if digest(restored)!=expected:
                raise ValueError("Restored bytes do not match the original")
        except BaseException:
            restored.unlink()
            raise
    return {"restored_sha256":expected}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    loc=sub.add_parser("locate")
    loc.add_argument("source",type=Path)
    loc.add_argument("output",type=Path)
    loc.add_argument("--text",required=True)
    hints=loc.add_mutually_exclusive_group()
    hints.add_argument("--screenshot",type=Path)
    hints.add_argument("--circle",type=Path)
    loc.add_argument("--read-analysis",type=Path,help="Optional same-image Stage 1 evidence, only used to veto candidates")
    loc.add_argument("--select",type=int,help="Explicitly confirmed numbered candidate, after inspecting preview")
    loc.add_argument("--confirm-preview",type=Path,help="Matching output directory from the numbered preview")
    rep=sub.add_parser("repair")
    rep.add_argument("source",type=Path)
    rep.add_argument("localization",type=Path)
    rep.add_argument("output",type=Path)
    undo=sub.add_parser("rollback")
    undo.add_argument("repair_dir",type=Path)
    undo.add_argument("restored",type=Path)
    a=p.parse_args()
    try:
        if a.command=="locate":
            report=locate(a.source,a.output,a.text,a.screenshot,a.circle,a.select,a.read_analysis,a.confirm_preview)
        elif a.command=="repair":
            report=repair(a.source,a.localization,a.output)
        else:
            report=rollback(a.repair_dir,a.restored)
    except (OSError,ValueError,KeyError,TypeError,RuntimeError,cv2.error) as e:
        p.exit(2,f"Not completed: {e}\n")
    print(json.dumps(report,ensure_ascii=False))

if __name__=="__main__":
    main()

