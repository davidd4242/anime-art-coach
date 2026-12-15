"""Region-level review cues for a sealed R2 analysis. This module cannot grant edit permission."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
from datetime import datetime, timezone

import cv2
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
R2 = HERE.parent
FROZEN = {
    "read.py": "7f70a8b1ee661f6a008b9ee5d653ae47669949f4043ee25adbef36502113596b",
    "cel.py": "aeeac481e8ae91cb4439a1a47091629e8cadb534b08447466d5846c7d563bcb6",
    "extract.py": "a1a93a04fc12f163f96ae70201a7d7ec493c292a303449f9a4915e3b94ac228b",
    "predict.py": "e789f60c662858ded2c9fb0f5b2ee1dd503f0b5d0a05e5780648735877573324",
}
NAMES = ["background", "hair", "face", "arm", "leg", "neck", "cloth", "shoe", "accessory", "unassigned"]
FILES = ("detection.json", "parts_id.png", "classes.png", "risk_bits.png", "uncertain.png")
POLICY = {
    "schema": "v15/region-review/1",
    "authorize_edit": False,
    "semantic_labels": "Retained by reference to the sealed R2 manifest; no relabeling or repair.",
    "native": "uncertain = R2 uncertain OR whole flagged arm and accessory components",
    "ranking": "Larger uint16 = earlier review; 0 outside. Same scale for all classes and works, no image-wise stretching. Not a probability.",
    "matched": "Diagnostic only: lowest K priorities at alpha >= 224, K = original R2 unflagged count there. Uniform expectation in tied group; do not drop existing warnings for actual review.",
    "scope": "Geometry and colour evidence can also fail. Unmarked means only that these checks did not raise an alert.",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def save(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")


def read(path):
    with Image.open(path) as im:
        return np.array(im)


def disc(radius):
    k = 2*max(1, round(radius))+1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def eyes_and_skin(det, lab, alpha):
    """Use independent eye windows to find cheek colours, never the parser's arm mask."""
    h, w = alpha.shape
    short = min(h, w)
    eyes = [np.mean(np.array(e["box"], dtype=float).reshape(2, 2), axis=0)
            for e in det["eyes"] if not e["closed_or_narrow"]]
    fallback = float(np.clip((det["evidence"].get("shape") or {}).get("w", .24*short), .08*short, .60*short))
    if len(eyes) != 2:
        return fallback, None, "no single pair of open eye windows"
    a, b = sorted(eyes, key=lambda p: p[0])
    d = float(np.linalg.norm(a-b))
    if d<max(5, .028*short) or d>.38*short:
        return fallback, None, "unreliable eye scale"
    tangent = (b-a)/d
    down = np.array([-tangent[1], tangent[0]])
    whead = 1.95*d
    points = [(a+b)/2 + d*(tangent*t + down*v) for t,v in [(-.39,.39), (0,.22), (.39,.39)]]
    patches = []
    rad = max(2, round(.105*d))
    for x,y in points:
        x, y = round(x), round(y)
        if not (rad<=x<w-rad and rad<=y<h-rad):
            continue
        sl = np.s_[y-rad:y+rad+1, x-rad:x+rad+1]
        keep = alpha[sl] >= 224
        if keep.mean() < .8:
            continue
        patches.append(np.median(lab[sl][keep], axis=0))
    if len(patches) < 2:
        return whead, None, "insufficient opaque cheek samples"
    patches = np.array(patches)
    dcol = np.linalg.norm((patches[None,:,:]-patches[:,None,:])/[48,20,20],axis=2)
    best = (dcol<1).sum(axis=1).argmax()
    compatible = dcol[best]<1
    if compatible.sum() < 2:
        return whead, None, "cheek samples disagree"
    sample = np.rint(np.median(patches[compatible],axis=0)).astype(int).tolist()
    return whead, sample, "eye-relative cheek medians in OpenCV Lab uint8"


def pose_banks(pose, shape, width):
    """A second network supplies raw pose views. Do not use semantic projected/occluded states."""
    h,w = shape
    views = np.asarray(pose["views_xy"], dtype=float)
    keys = pose["joint_order"]
    usable, records = {}, {}
    if views.ndim==3 and views.shape[1:]==(len(keys),2):
        for j,key in enumerate(keys):
            xy = views[:,j,:]
            xy = xy[np.isfinite(xy).all(axis=1)]
            if len(xy) < 2:
                continue
            center = np.median(xy, axis=0)
            p90 = float(np.percentile(np.linalg.norm(xy-center, axis=1),90))
            peak = float(pose["initial_joints"][key]["score"])
            use = bool(p90<.115*width and peak>=.48 and 0<=center[0]<w and 0<=center[1]<h)
            records[key] = {"raw_median":np.round(center,2).tolist(),"p90_px":round(p90,2),
                            "pose_peak":round(peak,4),"usable_for_geometry":use}
            if use:
                usable[key] = tuple(np.rint(center).astype(int).tolist())
    arms = np.zeros((h,w),np.uint8)
    legs = np.zeros_like(arms)
    for side in ("left_", "right_"):
        for mat, line, radius in ((arms,("shoulder","elbow","wrist"),.14),
                                  (legs,("hip","knee","ankle"),.175)):
            points = [usable.get(side+key) for key in line]
            for a,b in zip(points, points[1:]):
                if a and b and .13*width <= np.linalg.norm(np.subtract(a,b)) <= 2.3*width:
                    cv2.line(mat,a,b,1,max(1,round(2*radius*width)))
            for i,p in enumerate(points):
                if p:
                    cv2.circle(mat,p,max(2,round(width*(.275 if i==2 else radius))),1,-1)
    return arms!=0, legs!=0, records


def field_evidence(lab, cls, alpha, width):
    """Contour support from the input pigment, plus ink-independent semantic boundary distance."""
    edge = cv2.morphologyEx(cls,cv2.MORPH_GRADIENT,disc(1))!=0
    dist = cv2.distanceTransform(np.uint8((cls>0)&~edge),cv2.DIST_L2,5)
    k = disc(.012*width)
    gradient = cv2.morphologyEx(lab,cv2.MORPH_GRADIENT,k)
    contrast = (gradient[...,0]>26)|(gradient[...,1]>14)|(gradient[...,2]>14)
    silhouette = cv2.morphologyEx(np.uint8(alpha>=224),cv2.MORPH_GRADIENT,k)!=0
    support = cv2.dilate(np.uint8(contrast|silhouette),disc(.016*width))!=0
    return dist, support


def ratio(mask, domain):
    return float((mask & domain).sum())/max(1,int(domain.sum()))


def assess(record, ids, cls, lab, alpha, contour, arms, legs, width, colour):
    """One decision per connected R2 region; semantic vote and previous flags not accepted as inputs."""
    h,w = cls.shape
    l,t,r,b = map(int,record["box"])
    pad = max(4,round(.055*width))
    sl = np.s_[max(t-pad,0):min(b+pad,h),max(l-pad,0):min(r+pad,w)]
    area = ids[sl]==int(record["id"])
    require(int(area.sum())==record["pixels"] and np.all(cls[sl][area]==record["class_id"]), "Inconsistent part ID")
    mask = area.astype(np.uint8)
    rim = area & (cv2.erode(mask,disc(.009*width),borderType=cv2.BORDER_CONSTANT,borderValue=0)==0)
    # Count host support along the inside rim, not the area occupied by a large neighbouring garment.
    neighborhood = cls[sl]
    reach = disc(.045*width)
    host = {}
    for c in (1,2,3,5,6):
        if not np.any(neighborhood==c):
            continue
        near = cv2.dilate(np.uint8((neighborhood==c)&~area),reach)!=0
        host[NAMES[c]] = ratio(near,rim)
    attachment = max(host.values(),default=0.)
    line = ratio(contour[sl],rim)
    arm = ratio(arms[sl],area)
    leg = ratio(legs[sl]&~arms[sl],area)
    size = float(area.sum())/(width*width)
    skin = None
    if colour is not None:
        samples = lab[sl][area & (alpha[sl]>=224)].astype(np.float32)
        if len(samples)>=8:
            chroma = np.linalg.norm(samples[:,1:]-np.float32(colour[1:]), axis=1)
            skin = float(((chroma<=18)&(np.abs(samples[:,0]-colour[0])<=58)).mean())
    reasons = []
    if record["part"]=="arm":
        if arm < .32:
            reasons.append("no coherent arm-axis or wrist support")
        if leg > .23:
            reasons.append("a stable leg axis competes with the arm reading")
        if skin is None:
            reasons.append("no consistent cheek colour reference")
        elif skin < .36:
            reasons.append("pigment unlike the face; check sleeve, glove or object")
        if size>.82:
            reasons.append("unusually broad connected arm region")
        severity = .46*(1-arm)+.32*(1-skin if skin is not None else .55)+.16*leg+.06*min(1,size)
    else:
        if line < .48:
            reasons.append("no continuous contour support near the proposed perimeter")
        if attachment < .055:
            reasons.append("no distinct attachment to hair, face, arm, neck or clothing")
        if leg>.22 and host.get("hair",0)<.15:
            reasons.append("component coincides with a lower limb or foot")
        if skin is not None and skin>.43:
            reasons.append("large skin-colour field inside proposed ornament")
        if size>.68 or (max(r-l,b-t)>1.45*width and attachment<.23):
            reasons.append("large detached field; verify whether garment or limb")
        severity = (.22*(1-line)+.27*(1-min(1,attachment/.24))+.21*leg+
                    .17*(skin if skin is not None else 0.)+.13*min(1,size/.68))
    result = {"part_id":record["id"],"kind":record["part"],"box":record["box"],"pixels":record["pixels"],
              "flagged":bool(reasons),"reasons":reasons,"review_index":round(severity,6),
              "evidence":{"arm_geometry_fraction":round(arm,5),"competing_leg_fraction":round(leg,5),
                          "skin_fraction":None if skin is None else round(skin,5),
                          "perimeter_with_contour":round(line,5),"area_head_width_squared":round(size,5),
                          "nearby_host_rim":{k:round(v,5) for k,v in host.items() if v>0}}}
    return result

def analyse(folder, source, out, input_hash):
    det = load(folder/"detection.json")
    require(det["summary"]["source_sha256"]==input_hash, "Wrong source for analysis")
    with Image.open(source) as im:
        require(list(im.size)==det["summary"]["size"], "Source is not native size")
        rgba = np.array(im.convert("RGBA"))
    alpha = rgba[...,3]
    lab = cv2.cvtColor(rgba[...,:3],cv2.COLOR_RGB2LAB)
    cls = read(folder/"classes.png")
    ids = read(folder/"parts_id.png")
    previous = read(folder/"uncertain.png")!=0
    bits = read(folder/"risk_bits.png")
    require(cls.shape==ids.shape==alpha.shape==previous.shape==bits.shape, "Map size mismatch")
    require(np.array_equal(previous,bits!=0), "Inconsistent R2 uncertainty")
    require(cls.max()<len(NAMES) and cls.dtype==np.uint8, "Invalid native labels")
    width,colour,sample = eyes_and_skin(det,lab,alpha)
    arms,legs,joints = pose_banks(det["pose"],cls.shape,width)
    dist,contour = field_evidence(lab,cls,alpha,width)
    affected = np.isin(cls,[3,8])
    flags = np.zeros(int(ids.max())+1,bool)
    indexes = np.zeros(len(flags),np.float32)
    results = []
    for part in det["parts"]:
        if part["part"] not in ("arm","accessory"):
            continue
        row = assess(part,ids,cls,lab,alpha,contour,arms,legs,width,colour)
        n = row["part_id"]
        flags[n] = row["flagged"]
        indexes[n] = row["review_index"]
        results.append(row)
    require(sum(r["pixels"] for r in results)==int(affected.sum()), "Unreviewed candidate area")
    part_flag = flags[ids]
    combined = previous | part_flag
    # Only the R2 structural bits enter this diagnostic ordering. Ignore bit 1 (weak
    # semantic vote); unassigned is represented by the explicit class ID instead.
    # Structural warnings remain above ordinary interiors; high-priority part
    # conflicts and unknown regions are reviewed first. Never use rank to edit.
    edge = np.exp(-dist/max(1.5,.032*width))
    structure = (bits&254)!=0
    score = .035+.21*edge+.045*affected*indexes[ids]
    score += .30*structure+.035*((bits&12)!=0)+.036*((bits&32)!=0)
    score = np.where(part_flag, .74+.155*indexes[ids]+.055*edge+.025*structure,score)
    score = np.where(cls==9,.99,score)
    score = np.where(cls==0,0,score)
    priority = np.rint(65535*np.clip(score,0,1)).astype(np.uint16)
    require(not ((priority==0)&(cls!=0)).any(), "Missing foreground priority")
    new = part_flag & ~previous
    require(not (new & ~affected).any() and not (previous & ~combined).any(), "Risk scope widened incorrectly")
    scored = alpha>=224
    def counts(domain):
        return {"pixels":int(domain.sum()),"r2":int((previous&domain).sum()),
                "region":int((part_flag&domain).sum()),"additional":int((new&domain).sum()),
                "r3_union":int((combined&domain).sum()),"unmarked":int((~combined&domain).sum())}
    totals = {"alpha_ge_224":counts(scored),"r2_visible":counts(cls!=0),
              "arm":counts((cls==3)&scored),"accessory":counts((cls==8)&scored),
              "regions":len(results),"flagged_regions":int(flags.sum())}
    report = {**POLICY,"source_sha256":input_hash,"size":det["summary"]["size"],
              "scale_px":round(width,4),"cheek_lab_u8":colour,"skin_evidence":sample,
              "raw_pose_geometry":joints,"parts":results,"counts":totals,
              "ranking_cues":"Whole-region conflicts first; then voter-independent structural R2 flags and boundary distance. Missing semantic assignments are reviewed first. Raw pose + input colour and contour supply independent cues; host labels are only contextual hypotheses."}
    require(sha(source)==input_hash,"Source changed while reading")
    out.mkdir()
    for filename,arr in (("uncertain.png",combined),("part_flag.png",part_flag),("priority.png",priority)):
        with (out/filename).open("xb") as f:
            Image.fromarray(arr).save(f,format="PNG")
    save(out/"review.json",report)
    return {"source_sha256":input_hash,"size":report["size"],"counts":totals}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--r2",required=True,type=Path,help="Existing sealed R2 run directory")
    ap.add_argument("--sha",required=True,help="SHA-256 of that run's manifest.json")
    ap.add_argument("--out",required=True,type=Path,help="New directory directly beneath r3")
    ap.add_argument("sources",nargs="+",type=Path,help="Same original files passed to R2")
    args = ap.parse_args()
    cv2.setNumThreads(3)
    root = args.r2.resolve(strict=True)
    out = args.out.resolve()
    require(root.parent==R2 and not root.is_symlink(), "Expected an adjacent R2 run")
    require(out.parent==HERE and not out.exists(), "New direct child required")
    manifest = root/"manifest.json"
    require(not manifest.is_symlink() and sha(manifest)==args.sha,"R2 manifest mismatch")
    base = load(manifest)
    require(base["code_sha256"]==FROZEN and base["part_classes"]==NAMES,"Reader version mismatch")
    inputs = {}
    for source in args.sources:
        source = source.resolve(strict=True)
        name = source.parent.name if source.name.lower()=="input.png" else source.stem
        require(re.fullmatch(r"[\w-]{1,120}",name) and name in base["predictions"] and name not in inputs,
                "ID mismatch or duplicate input")
        digest = sha(source)
        require(digest==base["predictions"][name]["source_sha256"],"Source digest mismatch")
        for f in FILES:
            p = root/name/f
            require(p.resolve(strict=True)==p and sha(p)==base["files"][name+"/"+f], "R2 component mismatch")
        inputs[name] = (source,digest)
    source_code = sha(Path(__file__).resolve())
    out.mkdir()
    results = {}
    for name,(src,digest) in inputs.items():
        results[name] = analyse(root/name,src,out/name,digest)
        print(name, results[name]["counts"], flush=True)
    require(sha(manifest)==args.sha and sha(Path(__file__).resolve())==source_code, "Input changed")
    files = {str(q.relative_to(out)):sha(q) for q in sorted(out.rglob("*")) if q.is_file()}
    save(out/"manifest.json",{**POLICY,"generated_utc":datetime.now(timezone.utc).isoformat(),
        "code_sha256":source_code,"r2_manifest_sha256":args.sha,"predictions":results,"files":files})
    print("Frozen R3 manifest SHA-256:",sha(out/"manifest.json"),flush=True)


if __name__=="__main__":
    main()
