"""Flat-illustration measurements. No artist names, coordinates, colour keys, or scoring marks."""
from __future__ import annotations
import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt


def palette(rgb, lab, visible, base_ink):
    """Only use a line-driven parser on a plate with repeated dark narrow inks."""
    if visible.sum()<256:
        return None
    u=rgb.astype(np.uint32)
    keys=(u[...,0]<<16)+(u[...,1]<<8)+u[...,2]
    colors,counts=np.unique(keys[visible],return_counts=True)
    top=np.argsort(-counts)[:25]
    fraction=float(counts[top].sum()/visible.sum())
    if fraction<.24:
        return None
    inks=[]
    for i in top:
        if counts[i] < .0018*visible.sum():
            continue
        pixels=(keys==colors[i])&visible
        row=lab[pixels][0].astype(np.float32)
        if row[0]<115 and float(base_ink[pixels].mean())>.4:
            inks.append(row)
    if not inks:
        return None
    distances=np.full(visible.shape,1000,np.float32)
    for candidate in inks[:5]:
        distances=np.minimum(distances,np.linalg.norm(lab.astype(np.float32)-candidate,axis=2))
    # A dark blue skirt and the outlines may have similar values. Wide
    # regions of a *different* pigment are not contour lines.
    narrow=cv2.distanceTransform(np.uint8((distances<25)&visible),cv2.DIST_L2,5)
    r=max(2,round(min(visible.shape)*.004))
    broad=cv2.dilate(np.uint8(narrow>r),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,)*2))!=0
    return {"flat_fraction":round(fraction,4),"ink_centres":[p.tolist() for p in inks[:5]],
            "ink":visible&((distances<12)|((distances<25)&~broad)),
            "dark_fill":visible&(distances>=12)&(distances<25)&broad,
            "cut":visible&(distances<31)}


def components(mask, minimum):
    n, ids, stats, _=cv2.connectedComponentsWithStats(mask.astype(np.uint8),connectivity=4)
    for i in range(1,n):
        x,y,w,h,a=map(int,stats[i])
        if a>=minimum:
            sl=np.s_[y:y+h,x:x+w]
            yield sl,ids[sl]==i,(x,y,w,h,a)


def refine(cls, lab, paint, raw, geo, det, flags):
    # No prescribed pigment: learn local skin swatches from the subject's face.
    visible=cls>0
    y,x=np.ogrid[:cls.shape[0],:cls.shape[1]]
    x0,y0,bw,bh=cv2.boundingRect(np.uint8(visible))
    cx,chin,fw=geo["cx"],geo["cy"],geo["w"]
    info={"flat_fraction":raw["flat_fraction"],"line_lab_u8":raw["ink_centres"]}
    ink=raw["ink"]
    base=cls.copy()
    face=(base==2)&~ink
    skin=np.zeros(cls.shape,bool)
    samples=lab[face]
    if samples.size:
        colors,counts=np.unique(samples,axis=0,return_counts=True)
        top=np.argsort(-counts)
        normal=colors[top[0]].astype(np.float32)
        learned=[]
        for i in top[:5]:
            p=colors[i].astype(np.float32)
            if counts[i]<.027*len(samples) or p[0]<normal[0]-72 or np.linalg.norm(p[1:]-normal[1:])>25:
                continue
            close=np.linalg.norm(lab.astype(np.float32)-p,axis=2)<13
            skin|=close&visible
            learned.append(p.tolist())
            paint[close&visible]=2 if p[0]<normal[0]-20 else 1
        info["skin_lab_u8"]=learned
    # Restrict body proposals to the outer silhouette and an anatomically
    # supported half of the plate, not to fixed canvas fractions.
    joints=det["pose"]["joints"]
    hips=[v["xy"][1] for k,v in joints.items() if k.endswith("hip") and v["status"]=="projected"]
    hip=float(np.median(hips)) if hips else y0+.57*bh
    midline=float(np.median([v["xy"][0] for k,v in joints.items() if k.endswith("hip") and v["status"]=="projected"])) if hips else cx
    lower=(y>max(hip+.06*fw,y0+.59*bh)) & (np.abs(x-midline)<.86*fw)
    shin=np.zeros_like(skin)
    for sl,region,(l,t,w,h,n) in components(lower&skin,.024*fw**2):
        if h>.25*fw and h>1.12*w and t+h>hip+.33*fw:
            shin[sl][region]=True
    legs=[]
    for side in (x<midline,x>=midline):
        side_skin=shin&side
        if not side_skin.any():
            continue
        ys,xs=np.where(side_skin)
        heel=int(np.percentile(ys,99.3))
        line=float(np.median(xs[ys>np.percentile(ys,80)]))
        # Avoid extending a knee into a detached object beneath the boot.
        foot=side & (y>=heel-.005*fw) & (np.abs(x-line)<.68*fw) & visible & (base!=1)
        foot=cv2.morphologyEx(np.uint8(foot),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))!=0
        for sl,reg,(l,t,w,h,n) in components(foot,.015*fw**2):
            if t<=heel+.08*fw:
                cls[sl][reg & visible[sl]]=7
        legs.append({"last_skin_row":heel,"lower_leg_x":round(line,1)})
    info["leg_ends"]=legs
    # Integrate the dark exterior contour on each visible shin, not a
    # neighbouring overlapping prop, and close tiny holes in a skin island.
    rad=max(1,round(min(cls.shape)*.004))
    k=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*rad+1,)*2)
    joined=cv2.morphologyEx(np.uint8(shin),cv2.MORPH_CLOSE,k)!=0
    rim=(cv2.dilate(np.uint8(shin),k)!=0)&(cv2.erode(np.uint8(visible),k)==0)&ink
    shin|=((joined|rim)&visible&lower&(cls!=7))
    cls[shin]=4
    info["leg_axes"]=leg_axes(shin,midline,fw,joints)
    neck=(np.abs(x-cx)<.29*fw) & (y>=chin-.026*fw) & (y<chin+.24*fw)
    cls[skin&neck]=5
    # Resolve large mistaken ornamental fields only if their colours or host
    # extend to a garment. Keep compact jewellery and all head accessories.
    torso=visible & (y>=chin+.015*fw)&(y<hip+.30*fw)
    for sl,r,(l,t,w,h,n) in components(np.isin(base,[8,9])&torso, max(12,fw**2*.002)):
        if n>.06*fw**2 or (max(w,h)>.37*fw and min(w,h)<.20*fw):
            cls[sl][r & ~skin[sl]]=6
    exposed=skin & (y>chin+.02*fw) & (y<hip+.3*fw) & ~neck & ~shin & (base!=1)
    for sl,r,(l,t,w,h,n) in components(exposed,.018*fw**2):
        if np.any(base[sl][r]==3) or (abs((l+w*.5)-midline)>.35*fw and h>.16*fw):
            cls[sl][r]=3
    ornaments=[]
    for contour in cv2.findContours(raw["cut"].astype(np.uint8),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0]:
        l,t,w,h=cv2.boundingRect(contour)
        if not (.085*fw<min(w,h) and max(w,h)<.47*fw and .72<w/h<1.4):
            continue
        area=cv2.contourArea(contour)
        perimeter=cv2.arcLength(contour,True)
        if perimeter<1 or 4*np.pi*area/perimeter**2<.64:
            continue
        sl=np.s_[t:t+h,l:l+w]
        if (base[sl]==8).mean()<.25 or (base[sl]==2).mean()>.28:
            continue
        mask=np.zeros((h,w),np.uint8)
        cv2.drawContours(mask,[contour-[np.array([l,t],dtype=np.int32)]],-1,1,-1)
        use=(mask!=0)&visible[sl]
        cls[sl][use]=8
        flags[sl][use] |=16
        ornaments.append([l,t,l+w,t+h])
    info["ornament_contours"]=ornaments
    # Only bridge a sliver where neighbouring pixels on the same connected
    # plate have a clear majority. Preserve compact ornament contours.
    vote_size=max(5,2*round(.025*fw)+1)
    doubtful=(cls==9)|((cls==8)&torso&~skin)
    for l,t,r,b in ornaments:
        doubtful[t:b,l:r]=False
    for kind in (6,3,4,1,7):
        vote=cv2.boxFilter(np.float32(cls==kind),-1,(vote_size,vote_size))
        take=doubtful & (vote>.68) & visible
        cls[take]=kind
        doubtful[take]=False
    flags[(cls!=base)&visible]|=128
    # On flat plates infer a deposit (ink) from recurring narrow pigments;
    # for highlights only high values on a distinct, lighter material qualify.
    L=lab[...,0].astype(np.float32)
    for k in (1,6,7):
        use=(cls==k)&~ink
        if use.sum()<120:
            continue
        center=float(np.median(L[use]))
        # On hair, preserve long gradients. Reserve highlight and shade for
        # coherent outliers, not the lighter half of each gradient.
        if k==1:
            paint[use]=1
            paint[use & (L<center*.73)]=2
            paint[use & (L>center+39)]=3
        else:
            paint[use&(L>230)]=3
            if k==7:
                paint[use&(L<center-32)]=2
    paint[raw["dark_fill"]&(cls==6)]=2
    paint[ink]=4
    paint[~visible]=0
    cls[~visible]=0
    return info


def coherent_locks(rgb, ids, names, grid, cut):
    """Use closed illustrated contours first. Never join disjoint fragments solely
    because the colours agree. Each axis is a visible centreline, not a stroke order."""
    hair=np.isin(ids,[k for k,v in names.items() if v=="hair"])
    min_area=max(36,round(hair.sum()*.006))
    source=np.zeros_like(ids,dtype=np.uint16)
    tracks=[]
    for sl,region,(left,top,w,h,n) in components(hair & ~cut,min_area):
        if max(h,w)<min(hair.shape)*.04:
            continue
        number=len(tracks)+1
        transposed=w>1.5*h
        block=region.T if transposed else region
        axis=[]; widths=[]
        stride=max(2,round(min(hair.shape)*.004))
        for y in range(0,len(block),stride):
            x=np.flatnonzero(block[y])
            if len(x)<1:
                continue
            mid=int(x[len(x)//2])
            axis.append([left+y,top+mid] if transposed else [left+mid,top+y])
            widths.append(len(x))
        if len(axis)<3:
            continue
        source[sl][region]=number
        anchor=axis[len(axis)//2]
        tracks.append({"id":number,"part_id":int(np.bincount(ids[sl][region]).argmax()),"part":"hair",
                       "axis":axis,"pixels":n,"median_width":float(np.median(widths)),
                       "width_profile":widths,"scan_axis":"x" if transposed else "y",
                       "axis_rgb":np.rint(np.median(rgb[sl][region],axis=0)).astype(int).tolist(),
                       "box":[left,top,left+w,top+h],"grid":grid.locate(*anchor),
                       "arc_length":float(np.linalg.norm(np.diff(axis,axis=0),axis=1).sum())})
    if len(tracks)<2:
        return None
    # Assign the narrow contact seam only within the same visible hair island;
    # keep broad gaps and untracked hair explicitly unassigned.
    distance, nearest=distance_transform_edt(source==0,return_indices=True)
    missing=hair & (source==0) & (distance<=max(2,min(hair.shape)*.005))
    source[missing]=source[nearest[0][missing],nearest[1][missing]]
    counts=np.bincount(source.ravel())
    for t in tracks:
        t["pixels"]=int(counts[t["id"]])
    return source,tracks


def edge_order(tracks,contacts):
    """An uninterrupted strand at a T-junction can pass in front of a clipped one.
    Use image geometry only if both contact endpoints are supported."""
    index={r["id"]:r for r in tracks}
    for c in contacts:
        a,b=[index[k] for k in c["tracks"]]
        if c["samples"]<10 or a["scan_axis"]!=b["scan_axis"]:
            continue
        dim=int(a["scan_axis"]=="y")
        l,r=c["box"][dim],c["box"][dim+2]
        span=r-l
        if span<8:
            continue
        quality=[]
        for track in (a,b):
            x0,x1=track["box"][dim],track["box"][dim+2]
            quality.append(min(l-x0,x1-r)/max(span,track["median_width"],1))
        if max(quality) >= .28 and min(quality)<.08 and abs(quality[0]-quality[1])>.30:
            front,back=(a,b) if quality[0]>quality[1] else (b,a)
            c["prior_order"]=c["order"]
            c["order"]="occluded"
            c["front"],c["back"]=front["id"],back["id"]
            c["cue"]="T junction: one contour continues past both contact ends"
        elif c["order"]=="occluded":
            # A monocular depth estimate on cel-shaded art is not itself an
            # occlusion witness. Preserve the proposal but do not assert order.
            c["prior_order"]=c["order"]
            c["prior_front"],c["prior_back"]=c["front"],c["back"]
            c.update(order="uncertain",front=None,back=None,cue="depth proposal without a supported T junction")
    for c in contacts:
        if c["order"]=="occluded" and "cue" not in c:
            c.update(prior_order="occluded",prior_front=c["front"],prior_back=c["back"],
                     order="uncertain",front=None,back=None,cue="no common tracking axis or contact too short")


def leg_axes(shin,midline,fw,joints):
    """Infer bends from a visible centreline only. Covered ankles stay unobserved."""
    out=[]
    for left in (False,True):
        where=shin & ((np.arange(shin.shape[1])[None,:]>=midline)==left)
        name=("left" if left else "right")+"_knee"
        # Resolve anatomical laterality from hips, not a fixed screen side.
        a,b=joints.get("left_hip",{}),joints.get("right_hip",{})
        if not (a.get("status")==b.get("status")=="projected"):
            continue
        if a["xy"][0]<b["xy"][0]:
            name=("right" if left else "left")+"_knee"
        rows=np.flatnonzero(where.any(1))
        if len(rows)<max(24,.4*fw) or np.max(np.diff(rows))>3:
            continue
        centres=np.array([np.median(np.flatnonzero(where[y])) for y in rows])
        cut=max(2,len(rows)//15)
        rows=rows[cut:-cut]
        centres=centres[cut:-cut]
        straight=np.column_stack([np.ones(len(rows)),rows])
        best=None
        for i in range(len(rows)//4,3*len(rows)//4):
            basis=np.column_stack([straight,np.maximum(rows-rows[i],0)])
            weights=np.linalg.lstsq(basis,centres,rcond=None)[0]
            fit=basis@weights
            err=float(np.median(abs(fit-centres)))
            if best is None or err<best[0]:
                best=err,i,float(fit[i]),float(weights[-1])
        err,i,x,bend=best
        prior=joints.get(name,{})
        if abs(bend)<.075 or err>max(2,.02*fw):
            out.append({"joint":name,"status":"abstain","reason":"straight leg or unstable bend"})
            continue
        xy=[int(round(x)),int(rows[i])]
        out.append({"joint":name,"status":"candidate","xy":xy,"median_fit_px":round(err,3),"bend":round(bend,3)})
        if prior.get("status")=="uncertain" and where[xy[1],xy[0]]:
            # This result is a silhouette inference, never counted as direct
            # model projection by the evaluation contract.
            prior.update(prior_xy=prior["xy"],prior_status="uncertain",xy=xy,status="inferred",
                         under="leg",source="visible_leg_axis",cell=None)
    return out

