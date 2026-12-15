#!/usr/bin/env python3
"""Convert a plain screenshot + matching annotated screenshot to a native-bound circle."""
import argparse
import math
from pathlib import Path

import cv2
import numpy as np

from coach import digest, flat, load_image, screenshot_box


def convert(original, plain, annotated):
    source,_=load_image(original,True)
    before,_=load_image(plain)
    after,_=load_image(annotated)
    if before.shape!=after.shape:
        raise ValueError("Clean and annotated screenshots must have the same pixel dimensions.")
    if not np.array_equal(before[:,:,3],after[:,:,3]):
        raise ValueError("A change in screenshot transparency cannot be interpreted as a circle.")
    h,w=before.shape[:2]
    diff=np.abs(flat(before,238).astype(np.int16)-flat(after,238).astype(np.int16))
    changed=diff.max(2)>=48
    if changed.sum()<32 or float(changed.mean())>.22:
        raise ValueError("Image difference is too small or too broad for a single circle.")
    y,x=np.where(changed)
    (cx,cy),(d1,d2),deg=cv2.fitEllipse(np.column_stack((x,y)).astype(np.float32))
    r1,r2=d1*.5,d2*.5
    if min(r1,r2)<8 or max(r1,r2)>max(w,h)*.65 or max(r1,r2)>4*min(r1,r2):
        raise ValueError("Annotation is not a single supported circle or ellipse.")
    a=math.radians(deg)
    ca,sa=math.cos(a),math.sin(a)
    u=((x-cx)*ca+(y-cy)*sa)/r1
    v=(-(x-cx)*sa+(y-cy)*ca)/r2
    rad=np.hypot(u,v)
    if np.mean(np.abs(rad-1)<.26)<.94:
        raise ValueError("Annotation has an interior fill or additional marks.")
    gap=np.histogram(np.arctan2(v,u),bins=24,range=(-math.pi,math.pi))[0]
    if np.count_nonzero(gap)<22:
        raise ValueError("Annotation does not sufficiently encircle a target.")
    if abs(sa*ca)>.23 and abs(r1-r2)>min(r1,r2)*.18:
        raise ValueError("Rotated ellipses are not supported; use a plain circle.")
    rx=float(np.hypot(ca*r1,sa*r2))
    ry=float(np.hypot(sa*r1,ca*r2))
    if not (0<=cx-rx and cx+rx<w and 0<=cy-ry and cy+ry<h):
        raise ValueError("Annotation must be completely inside the screenshot.")
    match=screenshot_box(source,before)
    if not match:
        raise ValueError("Clean screenshot cannot be uniquely registered to the original.")
    return {"cx":cx,"cy":cy,"rx":rx,"ry":ry,"view_box":match["box"],"view_size":[w,h],
            "original_sha256":digest(original),"plain_sha256":digest(plain),
            "annotated_sha256":digest(annotated),"registration_rgb_error":match["mean_rgb_error"]}


def main():
    import json
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("original",type=Path)
    p.add_argument("clean_screenshot",type=Path)
    p.add_argument("annotated_screenshot",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    try:
        circle=convert(a.original,a.clean_screenshot,a.annotated_screenshot)
        with a.output.open("x",encoding="utf-8") as out:
            out.write(json.dumps(circle,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    except (ValueError,OSError,cv2.error) as exc:
        p.exit(2,"Circle not converted: "+str(exc)+"\n")


if __name__=="__main__":
    main()

