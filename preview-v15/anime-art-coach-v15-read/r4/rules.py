"""R4 optional interpretation overlay: never alter R2, never authorize an edit."""
from __future__ import annotations
import math

import cv2
import numpy as np

CLOTH, SHOE, ACCESSORY = 6, 7, 8


def frame(joints):
    """Reuse v14's geometric definition to locate its *exact* artificial cutoff."""
    body = [joints.get(k,{}) for k in ("left_shoulder","right_shoulder","left_hip","right_hip")]
    if any(j.get("status")!="projected" for j in body):
        return None
    a,b,c,d = [np.asarray(j["xy"],dtype=float) for j in body]
    distance = float(np.linalg.norm(a-b))
    rise = float((c[1]+d[1]-a[1]-b[1])/2)
    if distance<18 or not .62*distance < rise < 3.4*distance:
        return None
    return max(distance,.46*rise), (c+d)/2


def longest(mask):
    q = np.flatnonzero(np.diff(np.r_[False,mask,False]))
    return int(np.max(q[1::2]-q[::2])) if q.size else 0


def rejects(message):
    return {"decision":"abstain","reason":message,"pixels":0}


def legwear(c, opaque, lab, paint, joints, pose, propose):
    if pose is None:
        return rejects("Shoulders or hips not directly projected")
    span,_ = pose
    knees = [joints.get(side+"_knee",{}) for side in ("left","right")]
    if any(k.get("status")!="projected" for k in knees):
        return rejects("No two projected knees: v14 horizontal rule not established")
    if any(joints.get(s+"_ankle",{}).get("status")=="projected" for s in ("left","right")):
        return rejects("Visible ankle support; preserve possible shoes")
    cut = math.floor(max(q["xy"][1] for q in knees)+.23*span)+1
    margin = max(3,round(.018*span))
    if cut<=margin or cut+margin>=len(c):
        return rejects("Insufficient support on both sides")
    # Ignore any other curved/nearby interface. A colour match by itself is never enough.
    seam = (c[cut-1]==CLOTH)&(c[cut]==SHOE)
    trace = {"cut_y":cut,"adjacent_columns":int(seam.sum()),"longest_hit":longest(seam)}
    if longest(seam)<max(12,.15*span):
        return {**trace,**rejects("No long garment-to-shoe interface at classifier cut")}
    gradients = cv2.morphologyEx(lab,cv2.MORPH_GRADIENT,np.ones((3,3),np.uint8))
    smooth = ((gradients[...,0]<=18)&(gradients[...,1]<=10)&(gradients[...,2]<=10))
    eligible = ((c==CLOTH)|(c==SHOE)) & opaque & smooth & (paint!=4)
    stripe = np.s_[cut-margin:cut+margin,:]
    spread = np.ptp(lab[stripe],axis=0)
    continuity = (seam&eligible[stripe].all(0)&(spread[:,0]<=18)&(spread[:,1]<=10)&(spread[:,2]<=10))
    trace["unbroken_columns"] = int(continuity.sum())
    if longest(continuity)<max(8,.04*span):
        return {**trace,**rejects("Actual edge, ink or a colour break near the seam")}
    # A cuff with an outline cannot be crossed. Require the very same opaque
    # surface above and below, with a material-sized witness on each side.
    n,ids,stats,_ = cv2.connectedComponentsWithStats(np.uint8(eligible),connectivity=4)
    above = np.bincount(ids[:cut][c[:cut]==CLOTH],minlength=n)
    below = np.bincount(ids[cut:][c[cut:]==SHOE],minlength=n)
    minimum = max(64,.006*span**2)
    bridges = []
    accepted = np.zeros(n,bool)
    for i in np.unique(ids[cut,continuity]):
        if i==0 or min(above[i],below[i])<minimum or below[i]>4*above[i]:
            continue
        witness = longest(continuity&(ids[cut]==i))
        if witness<max(8,.04*span):
            continue
        accepted[i]=True
        x,y,w,h,_ = map(int,stats[i])
        bridges.append({"box":[x,y,x+w,y+h],"witness_px":witness,
                        "cloth_pixels_above":int(above[i]),"candidate_pixels_below":int(below[i])})
    if not bridges:
        return {**trace,**rejects("No substantial connected colour bridge")}
    chosen = (c[cut:]==SHOE) & accepted[ids[cut:]]
    propose[cut:][chosen] = CLOTH
    return {**trace,"decision":"review","reason":"A continuous material crosses v14's exact artificial cutoff, without projected ankles",
            "bridges":bridges,"pixels":int(chosen.sum())}


def paired_crop(c, opaque, lab, paint, joints, pose, propose):
    """A separate tentative cue for cropped paired fabric beneath one continuous garment."""
    if pose is None:
        return rejects("Shoulders or hips not directly projected")
    span,hip = pose
    if any(joints.get(side+"_"+joint,{}).get("status")=="projected"
           for side in ("left","right") for joint in ("knee","ankle")):
        return rejects("Visible leg or foot geometry; no cropped-pair assumption")
    if len(c)-hip[1]>.98*span or len(c)-hip[1]<.20*span:
        return rejects("Not a crop through the upper leg region")
    cheek = (c==2)&opaque&(paint==1)
    if cheek.sum()<max(50,.015*span**2):
        return rejects("No reliable exposed-skin contrast check")
    face = np.median(lab[cheek],axis=0)
    n,host,stats,_ = cv2.connectedComponentsWithStats(np.uint8((c==CLOTH)&opaque))
    if n<2 or stats[1:,4].max()<.35*span**2:
        return rejects("No single large garment support")
    garment = host==1+int(np.argmax(stats[1:,4]))
    pad = max(3,round(.02*span))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*pad+1,2*pad+1))
    adj = cv2.dilate(np.uint8(garment),kernel)>0
    conflict = cv2.dilate(np.uint8(np.isin(c,[1,2,3,4,5,7])),kernel)>0
    n,ids,stats,centres = cv2.connectedComponentsWithStats(np.uint8((c==ACCESSORY)&opaque))
    candidates = []
    for i in range(1,n):
        x,y,w,h,a=map(int,stats[i])
        if not (.06*span**2<=a<=.75*span**2 and w>.37*span and h>.16*span and w>h):
            continue
        if y<hip[1]-.01*span or y+h<len(c)-.04*span or abs(centres[i,0]-hip[0])>span:
            continue
        region = ids==i
        if region[-max(4,round(.045*span)):].any(axis=0).sum()<.15*span:
            continue
        inner = cv2.erode(region.astype(np.uint8),kernel)>0
        rim = region & ~inner
        near = float(adj[rim].mean()) if rim.any() else 0.
        if near<.1 or conflict[rim].mean()>.08 or (paint[region]==4).mean()>.12:
            continue
        core = inner & (paint!=4)
        if core.sum()<.45*a:
            continue
        hue = np.median(lab[core],axis=0)
        if np.linalg.norm(hue-face)<40:
            continue
        candidates.append((i,hue,core,{"box":[x,y,x+w,y+h],"core_pixels":int(core.sum()),
                                     "garment_rim":round(near,3)}))
    if len(candidates)!=2:
        return {**rejects("Need exactly two substantial, cropped panels on the same garment"),"qualifying":len(candidates)}
    a,b = sorted(candidates,key=lambda q:centres[q[0],0])
    if not centres[a[0],0] < hip[0] < centres[b[0],0]:
        return rejects("Both panels are on the same side")
    gap = b[3]["box"][0]-a[3]["box"][2]
    if gap>.23*span or gap<-.15*span:
        return rejects("Separated or substantially overlapping panel extents")
    delta = np.abs(a[1]-b[1])
    if delta[0]>31 or np.linalg.norm(delta[1:])>14:
        return rejects("The two lower panels lack a shared pigment family")
    chosen = a[2]|b[2]
    propose[chosen]=CLOTH
    return {"decision":"review","reason":"Paired non-skin, frame-truncated panels touch the same garment with no projected knee or ankle",
            "caution":"Possible hosiery only; paired accessories cannot be ruled out. Do not commit automatically.",
            "panels":[a[3],b[3]],"pixels":int(chosen.sum())}


def suggest(c,uncertain,paint,rgba,joints):
    if c.shape!=uncertain.shape or c.shape!=paint.shape or rgba.shape!=c.shape+(4,):
        raise ValueError("Native map sizes differ")
    pose = frame(joints)
    lab = cv2.cvtColor(rgba[:,:,:3],cv2.COLOR_RGB2LAB)
    opaque = rgba[:,:,3]>=224
    proposal = c.copy()
    rules = {k:f(c,opaque,lab,paint,joints,pose,proposal)
             for k,f in (("horizontal_continuity",legwear),("cropped_pair",paired_crop))}
    changed = proposal!=c
    if (changed&(~opaque|~np.isin(c,[7,8])|(proposal!=6))).any():
        raise ValueError("Proposal crossed its scope")
    if changed.sum()!=sum(r["pixels"] for r in rules.values()):
        raise ValueError("Inconsistent change counters")
    flagged = uncertain|changed
    return proposal,flagged,{"rules":rules,"changed":int(changed.sum()),"new_warnings":int((changed&~uncertain).sum()),
         "r2_alerts":int(uncertain.sum()),"candidate_alerts":int(flagged.sum()),"opaque_pixels":int(opaque.sum()),
         "counts_before":np.bincount(c.reshape(-1),minlength=10).tolist(),
         "counts_proposed":np.bincount(proposal.reshape(-1),minlength=10).tolist()}
