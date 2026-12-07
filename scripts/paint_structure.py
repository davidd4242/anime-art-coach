"""Keep source-supported paint structure when a material edit crosses a colour boundary."""
import cv2
import numpy as np

from detail_protection import restore, snapshot
from pastel import ramp


def retention(source, render, strength):
    """Return the fraction of each proposed material edit to take back."""
    scale = np.clip(min(source.shape[:2]) / 1000, .55, 2.)
    gray = cv2.cvtColor(source, cv2.COLOR_RGB2GRAY)
    smooth = cv2.GaussianBlur(gray, (0, 0), .8*scale)
    contrast = cv2.dilate(smooth, np.ones((7, 7), np.uint8)) - cv2.erode(smooth, np.ones((7, 7), np.uint8))
    chroma = np.max(source, axis=2) - np.min(source, axis=2)
    # On a pale surface the local shadow range may be only a few RGB codes.
    # Cap the edit relative to the surrounding range, including soft folds.
    pale = ramp(gray, .61, .83) * (1-ramp(chroma, .08, .28))
    spread = cv2.GaussianBlur(contrast, (0, 0), 3*scale)
    pale_limit = strength * (.025 + .20*spread)

    # A broad wash has a small second difference relative to its colour
    # excursion. Compare RGB so a nearly isoluminant dye ramp also qualifies.
    broad = cv2.GaussianBlur(source, (0, 0), 6*scale)
    step = max(2, round(6*scale))
    kernel = np.ones((2*step+1, 2*step+1), np.uint8)
    excursion = np.max(cv2.dilate(broad, kernel)-cv2.erode(broad, kernel), axis=2)
    curve = np.max(np.abs(source-broad), axis=2)
    wash = ramp(excursion, .016, .055) * (1-ramp(curve / np.maximum(excursion, .015), .25, .90))
    wash = cv2.GaussianBlur(cv2.dilate(wash, kernel), (0, 0), 3*scale)

    # A narrow ridge along a single dominant orientation describes a strand.
    # Retain its banks as well as its crest to preserve the signed contrast.
    block = max(3, round(8*scale) | 1)
    eig = cv2.cornerEigenValsAndVecs(smooth, block, 3)
    coherence = (eig[..., 0]-eig[..., 1]) / np.maximum(eig[..., 0]+eig[..., 1], 1e-6)
    crest = smooth - cv2.morphologyEx(smooth, cv2.MORPH_OPEN,
                                      cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (block, block)))
    strand = ramp(coherence, .48, .83) * ramp(crest, .009, .035) * ramp(smooth, .40, .68)
    strand = cv2.GaussianBlur(cv2.dilate(strand, kernel), (0, 0), 1.8*scale)

    delta = render-source
    amplitude = np.max(np.abs(delta), axis=2)
    # A sudden step in the *edit* at an inferred region boundary can introduce
    # ink or coloured specks even when source paint itself is perfectly smooth.
    # Require neighbouring support for large changes in each colour direction.
    supported = np.zeros_like(gray)
    for plane in cv2.split(delta):
        for sign in (1, -1):
            value = plane*sign
            bound = value
            for radius in (1, 3, 7):
                size = 2*radius+1
                local = cv2.erode(value, np.ones((size, size), np.uint8))
                bound = np.minimum(bound, np.maximum(local, 0) + (.018*radius/scale)*strength)
            np.maximum(supported, bound, out=supported)
    limit = np.minimum(supported, amplitude)
    limit += pale * (np.minimum(limit, pale_limit)-limit)
    # Keep diffuse pigment ramps while allowing locally supported darkening
    # of bright, non-directional reflection lobes.
    darken = ramp(-cv2.cvtColor(delta, cv2.COLOR_RGB2GRAY), .006, .038)
    gloss = darken * ramp(crest, .018, .065) * (1-strand)
    limit += wash*(1-gloss)*(np.minimum(limit, strength*(.030 + .30*curve))-limit)
    limit += strand*(np.minimum(limit, strength*.030)-limit)
    return 1 - np.divide(limit, amplitude, out=np.ones_like(limit), where=amplitude > 1e-6)


def reflection_shade(source, strength):
    """Measure broad local light above the diffuse body, after removing narrow strokes."""
    gray = cv2.cvtColor(source, cv2.COLOR_RGB2GRAY)
    scale = np.clip(min(gray.shape)/1000, .55, 2.)

    def opening(value, radius):
        r = max(1, round(scale*radius))
        disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*r+1, 2*r+1))
        return cv2.morphologyEx(value, cv2.MORPH_OPEN, disk)

    smooth = cv2.GaussianBlur(gray, (0, 0), 1.1*scale)
    thick = opening(smooth, 2.5)
    diffuse = opening(thick, 13)
    # Discount one-sided edges: a reflection must have a brighter interior
    # than the surrounding illumination, even after removing narrow strokes.
    surround = cv2.GaussianBlur(thick, (0, 0), 8*scale)
    relief = np.minimum(thick-diffuse, np.maximum(thick-surround, 0)*1.65)
    eig = cv2.cornerEigenValsAndVecs(smooth, max(5, round(11*scale) | 1), 3)
    isotropic = 1-ramp((eig[...,0]-eig[...,1])/np.maximum(eig[...,0]+eig[...,1],1e-6), .50, .92)
    # White lace separated by dark ink is not a sequence of round glints.
    # Estimate the lit side of the local surround; on near-white material,
    # the source has almost no headroom left for a distinct specular lobe.
    lit_body = cv2.GaussianBlur(cv2.dilate(smooth, np.ones((7, 7), np.uint8)), (0, 0), 6*scale)
    room = 1-ramp(lit_body, .79, .935)
    isotropic = cv2.GaussianBlur(isotropic, (0, 0), 2.3*scale)
    shade = strength * np.minimum(relief, .16) * ramp(relief, .014, .07)
    return shade * ramp(smooth, .53, .82) * isotropic * room * .80


def repair_islands(source, painted):
    """Small, newly discontinuous paint islands at seams of inferred materials."""
    def surround_error(rgb):
        codes = np.rint(np.clip(rgb, 0, 1)*255).astype(np.uint8)
        median = cv2.medianBlur(codes, 9).astype(np.float32)/255
        center = cv2.cvtColor(rgb, cv2.COLOR_RGB2Lab)
        surround = cv2.cvtColor(median, cv2.COLOR_RGB2Lab)
        return np.linalg.norm(center-surround, axis=2)

    old = surround_error(source)
    new = surround_error(painted)
    suspect = (new > 13) & (old < 15) & (new-old > 1.5)
    _, ids, stats, _ = cv2.connectedComponentsWithStats(np.uint8(suspect))
    small = stats[:, cv2.CC_STAT_AREA] <= 40
    small[0] = False
    # Include the antialiased fringe so restoring the core does not leave a ring.
    return cv2.dilate(np.uint8(small[ids]), np.ones((5, 5), np.uint8)).astype(bool)


def finish(raw, stack, source, silhouette, protect, strength, edit_highlights):
    painted = stack.composite()
    weight = retention(source, painted, strength)
    weight[np.max(np.abs(source-painted), axis=2) < .5/255] = 0
    shade = reflection_shade(source, strength) if edit_highlights else np.zeros_like(weight)
    # Darken only the interior of an editable surface, keeping reviewed features,
    # transparent margins, ink, and the existing catchlight protection.
    clearance = cv2.distanceTransform(np.uint8(silhouette), cv2.DIST_L2, 3)
    shade *= ramp(clearance, 1, 6)*(1-protect)
    estimated = painted + weight[..., None]*(source-painted)
    gray = cv2.cvtColor(estimated, cv2.COLOR_RGB2GRAY)
    gain = 1 - shade / np.maximum(gray, .15)
    islands = repair_islands(source, estimated*gain[..., None])
    weight[islands] = 1
    gain[islands] = 1
    active = weight > 0
    if active.any():
        restore(stack, snapshot(raw, active), weight)
    active = gain < 1
    if active.any():
        # Scale the absolute diffuse and screen radiance equally. The stored
        # screen coefficient is relative to the remaining headroom after shading.
        factor = gain[active, None]
        diffuse = stack.flat[active]*stack.shadow[active]
        stack.shadow[active] *= factor
        stack.highlight[active] *= (1-diffuse)*factor / np.maximum(1-diffuse*factor, 1e-7)
        stack.lines[..., :3][active] *= factor
