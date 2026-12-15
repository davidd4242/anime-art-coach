"""R5: a human-confirmed bag BOX anchors a review-only, thin-band trace.
No automatic bag detection, no R2 changes, no accepted class, no edit permission.
"""
from __future__ import annotations
import bisect
import math

import cv2
import numpy as np


class Band:
    """One measured horizontal cross-section and a link to its upstream neighbour."""
    __slots__ = ("x","y","w","slope","span","prev","score","n")
    def __init__(self,l,r,y,slope):
        self.x=(l+r)/2
        self.y=y
        self.w=r-l
        self.slope=slope
        self.span=self.w/math.hypot(1,slope)
        self.prev=None
        self.score=1.
        self.n=1

    def extend(self,history):
        for gap,(xx,bands) in enumerate(reversed(history),1):
            px=self.x-self.slope*gap
            radius=1.4+.12*self.w+.32*gap
            i,j=bisect.bisect_left(xx,px-radius),bisect.bisect_right(xx,px+radius)
            for prev in bands[i:j]:
                dw=abs(math.log(self.span/prev.span))
                angle=abs(math.atan(self.slope)-math.atan(prev.slope))
                if dw>.32 or angle>.37:
                    continue
                drift=abs((prev.x+gap*(self.slope+prev.slope)/2)-self.x)
                if drift>radius:
                    continue
                score=prev.score+1.-.6*dw-.3*drift/radius-.55*angle-.72*(gap-1)
                if score>self.score:
                    self.prev,self.score,self.n=prev,score,prev.n+1


def cross_sections(image,y_stop,scale,box_scale):
    """Find opposed, nearly parallel boundary gradients. RGB encodes local contrast only."""
    src=image[:y_stop+3]
    sigma=max(.68,.00088*scale)
    rgb=cv2.GaussianBlur(src[:,:,:3],(0,0),sigmaX=sigma)
    dx=cv2.Sobel(rgb,cv2.CV_32F,1,0,ksize=3,scale=.125)
    dy=cv2.Sobel(rgb,cv2.CV_32F,0,1,ksize=3,scale=.125)
    strength=np.einsum("ijk,ijk->ij",dx,dx)
    peaks=((strength>=3*8**2)&(strength>=cv2.dilate(strength,np.ones((1,3),np.uint8)))&
           (strength>np.roll(strength,1,axis=1))&(src[:,:,3]>=220))
    lo=max(3,.0048*scale)
    hi=min(.055*scale,.32*box_scale)
    for y in range(1,y_stop):
        xx=np.flatnonzero(peaks[y])
        # Only use pixels within the canvas; a transparent silhouette is not a clothing band.
        xx=xx[(xx>=3)&(xx<src.shape[1]-3)]
        if len(xx)<2:
            yield []
            continue
        d=dx[y,xx]
        norm=np.sqrt(strength[y,xx])
        slope=-np.einsum("ij,ij->i",d,dy[y,xx])/(norm*norm)
        keep=np.flatnonzero(abs(slope)<=2.45)
        d=(d/norm[:,None])[keep]
        slopes=slope[keep].tolist()
        xs=xx[keep].tolist()
        bands=[]
        for i,x in enumerate(xs):
            for j in range(i+1,len(xs)):
                r=xs[j]
                if r-x>hi*2.66:
                    break
                s=(slopes[i]+slopes[j])/2
                if not lo<=(r-x)/math.hypot(1,s)<=hi:
                    continue
                if abs(math.atan(slopes[i])-math.atan(slopes[j]))>.31 or d[i]@d[j]>-.50:
                    continue
                if src[y,x-2:r+3,3].min()<200:
                    continue
                bands.append(Band(x,r,y,s))
        yield sorted(bands,key=lambda a:a.x)


def contact(image,tip,box):
    """A rectangle alone is not a connector. Require both edges or a visible join
    to continue up to the rim. Never draw into an inferred, unmeasured gap.
    """
    x0,y0,x1,y1=box
    if tip.y<y0-.94*tip.span-2 or not x0-tip.w<=tip.x<=x1+tip.w:
        return None
    # Estimate the local direction from a short, observed tail, not the box centre.
    root=tip
    while root.prev and tip.y-root.y<max(5,.7*tip.span):
        root=root.prev
    slope=(tip.x-root.x)/max(1,tip.y-root.y)
    end_y=None
    z=lambda y: tip.x+(y-tip.y)*slope
    for y in range(max(tip.y,y0),tip.y+2+round(.94*tip.span)):
        if y<y1 and x0<=z(y)<x1:
            end_y=y
            break
    if end_y is None:
        return None
    # Do not use a long section already inside the bag as evidence for a strap.
    if root.y>=y0 and x0<=root.x<x1:
        return None
    # If a fastener, diagonal edge or unrelated fold terminates the band,
    # require a visible bridge in *every* intermediate row. Flat gap = veto.
    for y in range(tip.y+1,end_y):
        x=z(y)
        a,b=round(x-.78*tip.w),round(x+.78*tip.w)+1
        if a<0 or b>image.shape[1] or image[y,a:b,3].min()<200:
            return None
        strip=image[y,a:b,:3].astype(np.int16)
        mid=len(strip)//2
        if min(np.ptp(strip[:mid+1],axis=0).max(),np.ptp(strip[mid:],axis=0).max())<24:
            return None
    # A coarse body box is not an actual contour. Require a transverse edge
    # visible beside the point of contact, on the inboard side of the bag.
    ex=z(end_y)
    r=max(2,round(.10*tip.w))
    strength=0
    for side in (-1,1):
        flank=round(ex+side*.91*tip.w)
        if not x0<=flank<x1:
            continue
        row0=max(0,end_y-round(.62*tip.w))
        row1=min(y1,end_y+round(min(1.6*tip.w,.25*(y1-y0)))+2)
        block=image[row0:row1,max(x0,flank-r):min(x1,flank+r+1),:3]
        if len(block)<3:
            continue
        line=block.mean(1)
        strength=max(strength,float(abs(line[2:]-line[:-2]).max()))
    if strength<20:
        return None
    return {"rim_xy":[round(ex,2),end_y],"bridge_rows":max(0,end_y-tip.y-1),
            "transverse_contrast":round(strength,2)}


def suggest(image,bag_box):
    """Return native bool *review overlay*, plus evidence or explicit abstention.
    bag_box is an externally confirmed body rectangle [x0,y0,x1,y1), not a detection.
    """
    if image.dtype!=np.uint8 or image.ndim!=3 or image.shape[2]!=4:
        raise ValueError("Expected uint8 RGBA")
    h,w=image.shape[:2]
    out=np.zeros((h,w),bool)
    note={"review_only":True,"authorize_edit":False,"relabel":False,
          "bag_source":"confirmed_human_box" if bag_box is not None else None,
          "bag_box":bag_box,"default_enabled":False}
    def abstain(reason):
        return out,{**note,"status":"not_applicable","reason":reason,"proposed":False,
                    "pixels":0,"curve_xy":[]}
    if bag_box is None:
        return abstain("No independently confirmed bag body")
    if len(bag_box)!=4 or any(type(k) is not int for k in bag_box):
        return abstain("Malformed box")
    x0,y0,x1,y1=bag_box
    scale=min(w,h)
    if not (0<=x0<x1<=w and 0<=y0<y1<=h and min(x1-x0,y1-y0)>.03*scale):
        return abstain("Box outside canvas or too small")
    size=math.sqrt((x1-x0)*(y1-y0))
    need=max(.14*scale,.63*size)
    if y0<need:
        return abstain("Not enough room above the supplied body")
    depth=max(2,min(5,round(.003*scale)))
    history=[]
    chains=[]
    counts={"long_tips":0,"contact_tips":0,"stable_tips":0}
    note["diagnostics"]=counts
    ymax=min(h-1,y0+round(.48*(y1-y0))+1)
    for bands in cross_sections(image,ymax,scale,size):
        for b in bands:
            b.extend(history)
            if b.n<.83*need or b.y<y0-.07*scale:
                continue
            counts["long_tips"]+=1
            join=contact(image,b,bag_box)
            if join is None:
                continue
            counts["contact_tips"]+=1
            chain=[]
            q=b
            while q is not None:
                chain.append(q)
                q=q.prev
            height=chain[0].y-chain[-1].y+1
            widths=[q.span for q in chain]
            t10,med,t90=np.percentile(widths,[10,50,90])
            if height<max(need,5.5*med) or len(chain)<.85*height or t90>1.57*t10:
                continue
            if sum(q.y<y0 for q in chain)<.65*need:
                continue
            counts["stable_tips"]+=1
            quality=b.score*min(1.,t10/t90)/(1+.65*join["bridge_rows"]/med)
            chains.append((quality,chain,join,float(med)))
        history.append(([a.x for a in bands],bands))
        history=history[-depth:]
    if not chains:
        return abstain("No long, stable, opposed contours connected to the supplied body")
    chains.sort(key=lambda row:-row[0])
    quality,best,join,median=chains[0]
    # Nearly tied, distinct roots are ambiguous. Do not select based on colour or class.
    for score,other,alt,_ in chains[1:]:
        if score<.8*quality:
            break
        if math.dist(alt["rim_xy"],join["rim_xy"])>2*median:
            return abstain("Competing, spatially distinct pull points")
    # Only mark measured interior rows, never bridge a gap or edit a class.
    for q in best:
        l,r=math.ceil(q.x-.40*q.w),math.floor(q.x+.40*q.w)+1
        out[q.y,l:r]=True
    out[y0:y1,x0:x1]=False
    if not out.any():
        return abstain("No measured interior outside the body")
    points=[[q.x,q.y] for q in reversed(best)]
    return out,{**note,"status":"review","reason":"Continuous thin band contacts the confirmed body",
                "proposed":True,"pixels":int(out.sum()),"curve_xy":points,
                "median_width":round(median,2),"supported_rows":len(best),
                "vertical_span":best[0].y-best[-1].y+1,"contact":join}
