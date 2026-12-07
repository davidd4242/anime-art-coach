"""Local repairs to a finished paint stack. Bit planes identify overlapping repairs."""
import cv2
import numpy as np

from detail_protection import restore, snapshot

# Indexed palette. Primary classes have distinct colours, overlaps have unique colours.
PALETTE = np.array([
    (0, 0, 0), (245, 87, 62), (62, 145, 255), (185, 109, 211),
    (57, 211, 137), (234, 175, 64), (55, 208, 231), (186, 197, 175),
    (255, 225, 35), (255, 156, 38), (178, 195, 112), (225, 157, 135),
    (171, 223, 74), (239, 194, 95), (132, 223, 186), (255, 255, 255)
], np.uint8)
CLASSES = ('wash', 'pale_fold', 'strand', 'island')


def disk(radius):
    size = 2*max(1, round(radius)) + 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def feather(seed, core, fringe):
    """Finite support with a full-strength core and a smooth falloff."""
    if not seed.any():
        return np.zeros(seed.shape, np.float32)
    d = cv2.distanceTransform(np.uint8(~seed), cv2.DIST_L2, 5)
    t = np.clip((core + fringe - d) / fringe, 0, 1)
    return t*t*(3-2*t)


def gray(rgb):
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def wash_protection(source, render, smooth, painted, allowed, scale, strength):
    lum, lit = gray(smooth), gray(painted)
    chroma, new_chroma = np.ptp(smooth, axis=2), np.ptp(painted, axis=2)
    wide = cv2.GaussianBlur(chroma, (0, 0), 4*scale)
    excursion = cv2.dilate(wide, disk(6*scale)) - cv2.erode(wide, disk(6*scale))
    # A bleaching edit can also occur on flat pigment. Require a broad body
    # with a measurable chroma excursion inside the erased area.
    loss = chroma-new_chroma
    strength = max(strength, 1/255)  # Sub-code shifts cannot estimate a full-strength colour.
    projected_loss = loss / strength
    erased = ((chroma > 20) & (projected_loss > 17) & (projected_loss > .33*chroma)
              & (lum + (lit-lum)/strength > 180) & allowed)
    interior = cv2.erode(np.uint8(erased), disk(4*scale))
    _, ids, stats, _ = cv2.connectedComponentsWithStats(interior)
    cores = np.zeros(len(stats), bool)
    for i, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if area < 95*scale**2:
            continue
        roi = np.s_[y:y+h, x:x+w]
        part = ids[roi] == i
        values = wide[roi][part]
        lo, hi = np.percentile(values, (5, 95))
        original = smooth[roi][part]
        projected = original + (painted[roi][part] - original)/strength
        neutral_fraction = np.mean(np.ptp(projected, axis=1) < 14)
        cores[i] = ((hi-lo > 22 and neutral_fraction >= .10)
                    or (hi-lo > 12 and neutral_fraction >= .80))
    if not cores.any():
        return np.zeros_like(lum), np.zeros_like(allowed)
    distance = cv2.distanceTransform(np.uint8(~cores[ids]), cv2.DIST_L2, 5)
    reach = np.clip((32*scale-distance)/(18*scale), 0, 1)
    reach = reach*reach*(3-2*reach)
    wash = (loss > 4) & (loss > .22*chroma) & (excursion > 2) & (lit-lum > 3)
    wash_weight = feather(wash & (reach > 0) & allowed, 4*scale, 9*scale) * reach

    # Narrow sections of a wash may end at ink. Where bleaching breaks a
    # local pigment transition, restore both banks of that new seam.
    def edge(v):
        gradient = [cv2.Sobel(v, -1, dx, dy, scale=.125) for dx, dy in ((1, 0), (0, 1))]
        return np.sqrt(sum(np.einsum('ijk,ijk->ij', g, g) for g in gradient))
    src_lab, dst_lab = (cv2.cvtColor(v/255, cv2.COLOR_RGB2Lab) for v in (source, render))
    old_edge, new_edge = edge(src_lab), edge(dst_lab)
    pigment = (loss > 5) & (loss > .17*chroma) & (excursion > 2) & (lit-lum > 2)
    seam = (new_edge > 3) & (new_edge > old_edge+1.8) & (distance < 74*scale) & allowed
    pigment_seam = seam & (cv2.dilate(np.uint8(pigment), disk(3*scale)) > 0)
    np.maximum(wash_weight, feather(pigment_seam, 2*scale, 9*scale), out=wash_weight)

    return wash_weight, seam


def fold_protection(lum, lit, chroma, shift, seam, allowed, scale, strength):
    def relief(v):
        return cv2.GaussianBlur(v, (0, 0), 5*scale) - v
    fold, after = relief(lum), relief(lit)
    pale = ((lum > 175) & (chroma < 24) & (fold > 2.5) & (after < .55*fold)
            & (lit-lum > 3) & allowed)

    fold_weight = np.clip(.8*(fold-after), 0, 16)/np.maximum(1, shift)
    fold_weight = np.where(shift > 0, np.minimum(1, fold_weight), 0)
    pale_weight = feather(pale, 1.5*scale, 3*scale)*fold_weight
    # An erased, broad fold has little residual signal at its centre at fine
    # scale. Compare its depth to the lit bank before and after near-white clipping.
    src_fold, dst_fold = (cv2.morphologyEx(v, cv2.MORPH_BLACKHAT, disk(14*scale))
                          for v in (lum, lit))
    clipped = ((chroma < 22) & (lum > 175) & (lum+(lit-lum)/max(strength, 1/255) > 246)
               & (lit-lum > 20*strength) & (src_fold > 14) & (dst_fold < .55*src_fold) & allowed)
    broad_weight = np.clip(.6*(src_fold-dst_fold)/np.maximum(1, shift), 0, .38)
    broad_weight *= (shift > 0)*feather(clipped, 0, 3*scale)
    np.maximum(pale_weight, broad_weight, out=pale_weight)
    fold_seam = seam & (cv2.dilate(np.uint8(pale), disk(4*scale)) > 0)
    np.maximum(pale_weight, feather(fold_seam, 6*scale, 9*scale), out=pale_weight)
    return pale_weight


def strand_protection(lum, lit, shift, hair, scale):
    major, minor = cv2.cornerEigenValsAndVecs(lum, max(3, round(14*scale) | 1), 3)[..., :2].transpose(2, 0, 1)
    ridge, edited = (cv2.morphologyEx(v, cv2.MORPH_TOPHAT, disk(4*scale)) for v in (lum, lit))
    strand = ((lum > 165) & (major > 7*(minor+.01)) & (ridge > 5)
              & (edited < .62*ridge) & hair)
    # Only recover the missing local relief. A spatially constant tone change
    # has zero cost here and remains in the result.
    high = cv2.dilate(shift, disk(4*scale))
    low = cv2.erode(shift, disk(4*scale))
    excess = np.where(shift >= 0, shift-np.maximum(0, low), np.minimum(0, high)-shift)
    missing = cv2.dilate(np.where(strand, ridge-edited, 0), disk(4*scale))
    cap = np.clip(np.minimum(excess, 2*missing) / np.maximum(np.abs(shift), 1), 0, 1)
    return feather(strand, 1.2*scale, 2.5*scale)*cap


def surround_error(rgb):
    codes = np.ascontiguousarray(np.rint(rgb).clip(0, 255).astype(np.uint8))
    def lab(v):
        return cv2.cvtColor(v.astype(np.float32)/255, cv2.COLOR_RGB2Lab)
    colors = lab(codes)
    return colors, np.linalg.norm(colors-lab(cv2.medianBlur(codes, 9)), axis=2)


def islands(reference, render, visible):
    before, old = reference
    after, new = surround_error(render)
    suspect = (new > 15) & (old < 15) & (np.linalg.norm(after-before, axis=2) > 5) & visible
    _, ids, stats, _ = cv2.connectedComponentsWithStats(np.uint8(suspect))
    marked = np.zeros(visible.shape, np.uint8)
    for i, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if area > 40:
            continue
        sl = np.s_[max(0,y-2):y+h+2, max(0,x-2):x+w+2]
        core = ids[sl] == i
        ring = (cv2.dilate(core.astype(np.uint8), disk(2)) > 0) & ~core & visible[sl]
        if not ring.any():
            continue
        def contrast(field):
            return np.linalg.norm(np.median(field[sl][core], axis=0)-np.median(field[sl][ring], axis=0))
        if contrast(after) > 15 and contrast(before) <= 15:
            marked[sl] |= core
    return feather(marked > 0, 2.5, 6.)


def protection(source, render, allowed, hair, strength):
    """Compute weights in the edited bounding box, leaving exterior pixels untouched."""
    scale = float(np.clip(min(source.shape[:2])/1000, .6, 2.))
    active = allowed & (np.max(np.abs(source-render), axis=2) >= .5/255)
    flags = np.zeros(active.shape, np.uint8)
    weight = np.zeros(active.shape, np.float32)
    x, y, w, h = cv2.boundingRect(active.astype(np.uint8))
    if not w:
        return weight, flags
    pad = int(np.ceil(30*scale))
    region = np.s_[max(0,y-pad):y+h+pad, max(0,x-pad):x+w+pad]
    src, dst = source[region]*255, render[region]*255
    valid = active[region]
    magnitude = np.max(np.abs(src-dst), axis=2)
    local = weight[region]
    def add(index, proposed):
        proposed[(~valid) | (proposed*magnitude < .5)] = 0
        flags[region][proposed > 0] |= 1 << index
        np.maximum(local, proposed, out=local)
    permitted = allowed[region]
    smooth, painted = (cv2.GaussianBlur(v, (0, 0), .8*scale) for v in (src, dst))
    lum, lit, shift = gray(smooth), gray(painted), gray(dst-src)
    wash, seam = wash_protection(src, dst, smooth, painted, permitted, scale, strength)
    add(0, wash)
    add(1, fold_protection(lum, lit, np.ptp(smooth, axis=2), shift, seam, permitted, scale, strength))
    add(2, strand_protection(lum, lit, shift, hair[region] & permitted, scale))
    reference = surround_error(src)
    # A corrected core can expose a second speck along the same seam.
    for _ in range(3):
        repair = islands(reference, dst + local[..., None]*(src-dst), permitted)
        if not np.any(repair > local):
            break
        add(3, repair)
    return weight, flags


def hair_context(groups, materials, face, eyes):
    """Include the fringe above detected eyes even when pale hair was labelled cloth."""
    hair = np.uint8(np.isin(groups, [g for g, material in materials.items() if material == 'hair']))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(face))
    for i, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if area < 16:
            continue
        roi = np.s_[y:y+h, x:x+w]
        eye_y = np.nonzero(eyes[roi] & (labels[roi] == i))[0]
        if eye_y.size:
            center = (x+w//2, y+round(float(np.median(eye_y))-.27*w))
            cv2.ellipse(hair, center, (max(1,round(.57*w)), max(1,round(.47*w))),
                        0, 0, 360, 1, cv2.FILLED)
    return hair.astype(bool)


def finish(raw, stack, source, allowed, hair, strength):
    weight, flags = protection(source, stack.composite(), allowed, hair, strength)
    if weight.any():
        restore(stack, snapshot(raw, weight > 0), weight)
    return flags


def write_mask(path, flags):
    from PIL import Image
    image = Image.fromarray(flags)
    image.putpalette(PALETTE.ravel().tolist())
    image.save(path)
