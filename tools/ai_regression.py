"""Compare the artist renderer with 64d346d on external PNGs and both public originals."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
BASE = '64d346d9ba2cc4101ba022b6c109d3ca5814f91a'
BOXES = {'sleeve': (330, 820, 480, 1010), 'apron': (400, 860, 620, 1100),
         'bangs': (430, 300, 700, 470)}
R6 = '5ecb1bf02a616993aa570b6df8b882a9d9bc39a4'
STRENGTHS = (1., .65)
CLASSES = ('wash', 'pale_fold', 'strand', 'island')


def lab(rgb):
    return cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2Lab)


def crop(array, box):
    x, y, right, bottom = box
    return array[y:bottom, x:right]


def gradient(colors):
    dx, dy = (cv2.Sobel(colors, -1, x, y, ksize=3, scale=1/8)
              for x, y in ((1, 0), (0, 1)))
    return np.sqrt(np.sum(dx*dx + dy*dy, axis=2))


def disk(radius):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1, 2*radius+1))


def top(lum, radius):
    return cv2.morphologyEx(lum, cv2.MORPH_TOPHAT, disk(radius))


def local_metrics(before, after):
    sleeve = BOXES['sleeve']
    src_edge, dst_edge = (crop(gradient(field), sleeve) for field in (before, after))
    hard = (dst_edge > 5) & (dst_edge > src_edge + 3)
    apron = crop(before, BOXES['apron'])
    pale = (apron[..., 0] >= 72) & (np.hypot(apron[..., 1], apron[..., 2]) <= 14)
    src_sd, dst_sd = (float(crop(field, BOXES['apron'])[..., 0][pale].std())
                      for field in (before, after))

    # Interior of the fringe in the 270 x 170 crop, above the eyes and between the flowers.
    src, dst = (crop(field, BOXES['bangs'])[..., 0] for field in (before, after))
    hair = np.zeros(src.shape, np.uint8)
    cv2.fillPoly(hair, [np.int32([(49, 112), (66, 51), (115, 14), (178, 4), (195, 36),
                                 (194, 83), (161, 132), (128, 144), (60, 137)])], 1)
    smooth = cv2.GaussianBlur(src, (0, 0), .8)
    major, minor = cv2.cornerEigenValsAndVecs(smooth, 9, 3)[..., :2].transpose(2, 0, 1)
    source_ridge, render_ridge = (top(cv2.GaussianBlur(v, (0, 0), .8), 4) for v in (src, dst))
    strand = (hair > 0) & (major > 5*(minor + .01)) & (source_ridge > 2.5) & (src > 60)
    kept = strand & (render_ridge >= .7*source_ridge)
    return dict(new_hard_edges=int(hard.sum()), pale_pixels=int(pale.sum()),
                source_L_std=src_sd, render_L_std=dst_sd, pale_std_ratio=dst_sd/src_sd,
                strand_pixels=int(strand.sum()), retained_strand_pixels=int(kept.sum()),
                strand_retention=float(kept.sum()/strand.sum()))


def spot_counts(src_rgb, dst_rgb, src, dst, visible):
    # Median reference finds candidates. Validate each against its actual 2-px ring.
    def residual(rgb, colors):
        return np.linalg.norm(colors - lab(cv2.medianBlur(rgb, 9)), axis=2)
    seed = ((residual(dst_rgb, dst) > 15) & (residual(src_rgb, src) < 15)
            & (np.linalg.norm(dst-src, axis=2) > 5) & visible)
    _, ids, stats, _ = cv2.connectedComponentsWithStats(seed.astype(np.uint8))
    spots = []
    for i, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if area > 40:
            continue
        x0, y0 = max(0, x-2), max(0, y-2)
        sl = np.s_[y0:y+h+2, x0:x+w+2]
        part = ids[sl] == i
        ring = (cv2.dilate(part.astype(np.uint8), disk(2)) != 0) & ~part & visible[sl]
        if not ring.any():
            continue
        def contrast(field):
            return np.linalg.norm(np.median(field[sl][part], axis=0) - np.median(field[sl][ring], axis=0))
        if contrast(dst) > 15 and contrast(src) <= 15:
            spots.append([int(x), int(y), int(w), int(h), int(area)])
    return spots


def reflection_counts(src, dst, visible):
    # Source-defined bright islands. Test relief against the same local opening in both renders.
    src_l, dst_l = (cv2.GaussianBlur(field[..., 0], (0, 0), 1.) for field in (src, dst))
    before, after = top(src_l, 9), top(dst_l, 9)
    seed = (src_l > 60) & (before >= 5) & visible
    n, labels, stats, _ = cv2.connectedComponentsWithStats(seed.astype(np.uint8))
    area = stats[:, cv2.CC_STAT_AREA]
    candidates = (area >= 8) & (area <= 2000)
    candidates[0] = False
    def mean(field):
        return np.bincount(labels.ravel(), weights=field.ravel(), minlength=n) / np.maximum(area, 1)
    loss = mean(before-after)
    weaker = candidates & (loss >= 1) & (loss >= .15*mean(before)) & (mean(src_l-dst_l) >= 1)
    return int(candidates.sum()), int(weaker.sum())


def panel(images, path, box=None):
    tiles = [im.crop(box).resize(((box[2]-box[0])*2, (box[3]-box[1])*2),
                                 Image.Resampling.NEAREST) if box else im for im in images]
    w, h = tiles[0].size
    sheet = Image.new('RGB', (3*w, h+24), 'white')
    draw = ImageDraw.Draw(sheet)
    for i, (tile, label) in enumerate(zip(tiles, ('Source', '64d346d', 'R6b'))):
        sheet.paste(tile, (w*i, 24), tile.getchannel('A'))
        draw.text((w*i+8, 5), label, fill='black')
    sheet.save(path)


def measure(images, localized):
    source = np.asarray(images[0])
    before = lab(source[..., :3])
    rows = {}
    for role, image in zip(('baseline', 'current'), images[1:]):
        if image.size != images[0].size:
            raise ValueError('output size changed')
        pixels = np.asarray(image)
        after = lab(pixels[..., :3])
        visible = source[..., 3] >= 128
        spots = spot_counts(source[..., :3], pixels[..., :3], before, after, visible)
        total, weaker = reflection_counts(before, after, visible)
        row = dict(size=list(image.size), alpha_equal=bool(np.array_equal(source[..., 3], pixels[..., 3])),
                   reflection_candidates=total, weakened_reflections=weaker, new_spots=len(spots),
                   spot_boxes_xywh_area=spots,
                   changed_visible_pixels=int(((np.linalg.norm(after-before, axis=2) >= 2) & visible).sum()))
        if localized:
            row.update(local_metrics(before, after))
            x0, y0, x1, y1 = BOXES['bangs']
            row['bangs_spots'] = sum(x < x1 and y < y1 and x+w > x0 and y+h > y0
                                     for x, y, w, h, _ in spots)
        rows[role] = row
    return rows


def change_stats(delta, visible):
    magnitude = np.abs(delta).max(axis=2)[visible]
    if not magnitude.size:
        return dict(mean_max_rgb=None, fraction_gt8=None, fraction_gt20=None)
    return dict(mean_max_rgb=float(magnitude.mean()), fraction_gt8=float((magnitude > 8).mean()),
                fraction_gt20=float((magnitude > 20).mean()))


def comparison(images, r6_image, mask_image):
    source, baseline, current, r6 = [np.asarray(im, dtype=np.int16)
                                     for im in (*images, r6_image)]
    if mask_image.mode != 'P' or mask_image.size != images[0].size:
        raise ValueError('invalid indexed structure mask')
    flags = np.asarray(mask_image)
    if r6.shape != source.shape or not np.array_equal(r6[..., 3], source[..., 3]):
        raise ValueError('R6 dimensions or alpha differ from source')
    if flags.max() > 15:
        raise ValueError('unknown paint structure class')
    visible = source[..., 3] > 0
    base_delta, r6_delta, new_delta = [im[..., :3] - source[..., :3] for im in (baseline, r6, current)]
    strongest = np.abs(base_delta).argmax(axis=2)[..., None]
    old, new = (np.take_along_axis(delta, strongest, axis=2)[..., 0] for delta in (base_delta, new_delta))
    eligible = visible & (np.abs(old) > 8)
    retained = (np.sign(new) == np.sign(old)) & (np.abs(new) > 8) & (2*np.abs(new) >= np.abs(old))
    def counts(selection):
        total = int(np.count_nonzero(selection))
        kept = int(np.count_nonzero(selection & retained))
        return dict(eligible=total, kept=kept, fraction=kept/total if total else None)
    difference = np.max(np.abs(new_delta-base_delta), axis=2)
    return dict(change_vs_source={name: change_stats(delta, visible) for name, delta in
                                  zip(('baseline', 'r6', 'r6b'), (base_delta, r6_delta, new_delta))},
                retention_all=counts(eligible), retention_outside=counts(eligible & (flags == 0)),
                baseline_difference_mean=float(difference[visible].mean()) if visible.any() else None,
                unequal_outside_pixels=int(np.count_nonzero((difference > 0) & (flags == 0))),
                visible_pixels=int(visible.sum()),
                mask_coverage={name: float(np.count_nonzero(visible & ((flags & (1 << bit)) > 0))
                                           / max(1, visible.sum())) for bit, name in enumerate(CLASSES)},
                mask_union_fraction=float(np.count_nonzero(visible & (flags > 0)) / max(1, visible.sum())))


def render(script, source, strength, dest, keep_mask=False):
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        subprocess.run([sys.executable, str(script), str(source), '-o', tmp, '--preset', 'artist',
                        '--strength', str(strength)], check=True)
        seconds = json.loads((Path(tmp)/'report.json').read_text())['seconds']
        shutil.copyfile(Path(tmp)/'result.png', dest)
        if keep_mask:
            shutil.copyfile(Path(tmp)/'debug_paint_structure.png', dest.parent/'debug_paint_structure.png')
    return seconds


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_metrics(summary, destination):
    for name, rows in summary['cases'].items():
        for row in rows.values():
            base, current = row['baseline'], row['current']
            checks = {'alpha_equal': current['alpha_equal'],
                      'size_equal': base['size'] == current['size']}
            checks['within_time_budget'] = row['time_ratio'] <= 1.3
            checks['outside_identical'] = row['unequal_outside_pixels'] == 0
            for key, threshold in [('retention_all', .70), ('retention_outside', .85)]:
                fraction = row[key]['fraction']
                checks[key] = fraction is None or fraction >= threshold
            if name in ('momo', 'starfish'):
                checks['public_difference'] = row['baseline_difference_mean'] <= 1
                checks['public_retention'] = row['retention_all']['fraction'] >= .90
            if 'new_hard_edges' in current:
                checks.update(sleeve_edges_near_zero=current['new_hard_edges'] <= 5,
                              apron_contrast=current['pale_std_ratio'] >= .70,
                              strand_retention=current['strand_retention'] >= .80,
                              clear_bangs=current['bangs_spots'] == 0)
            row['checks'] = checks
    destination.write_text(json.dumps(summary, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--samples', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--baseline-only', action='store_true')
    mode.add_argument('--reuse-baseline', action='store_true')
    parser.add_argument('--r6-output', type=Path,
                        help='reuse prior R6 PNGs and their source-bound baseline manifest')
    args = parser.parse_args()
    if args.r6_output and args.r6_output.resolve() == args.output.resolve():
        parser.error('R6 history must be separate from the output')
    sources = sorted(args.samples.glob('*.png'))
    if not sources:
        parser.error('no sample PNGs')
    args.output.mkdir(parents=True, exist_ok=True)
    public = [ROOT/'examples'/name for name in ('momo.png', 'starfish.png')]
    if len({p.stem for p in sources+public}) != len(sources+public):
        parser.error('each source must have a distinct stem')
    summary = dict(baseline_commit=BASE, r6_commit=R6, boxes_xyxy=BOXES, cases={},
                   comparison_domain='alpha > 0; RGB max absolute channel in 8-bit codes',
                   retention_definition='at baseline strongest absolute channel (RGB tie order), '
                       'same sign, >8 codes and >=50% of baseline amplitude',
                   mask_encoding={name:1 << i for i, name in enumerate(CLASSES)},
                   thresholds=dict(hard_edge='Sobel Lab magnitude >5 and >source+3',
                       pale='source L* >=72 and C* <=14', strand='coherent bright ridge, >=70% source relief',
                       spot='8-connected, <=40 px, ring deltaE76 >15 only after rendering',
                       weakened='source bright island, mean relief drops >=15% and >=1 L*, mean L* drops >=1'))
    with tempfile.TemporaryDirectory() as checkout:
        def checkout_script(commit):
            directory = Path(checkout)/commit
            directory.mkdir()
            archive = directory/'scripts.tar'
            subprocess.run(['git', '-C', str(ROOT), 'archive', '-o', str(archive), commit, 'scripts'], check=True)
            shutil.unpack_archive(archive, directory)
            return directory/'scripts'/'redraw.py'
        if not args.reuse_baseline:
            baseline = checkout_script(BASE)
        if not args.r6_output and not args.baseline_only:
            r6_script = checkout_script(R6)
        for source in sources + public:
            rows = summary['cases'][source.stem] = {}
            for strength in STRENGTHS:
                dest = args.output/source.stem/f'{strength:g}'
                dest.mkdir(parents=True, exist_ok=True)
                base_png, current_png = (dest/name for name in ('baseline.png', 'current.png'))
                meta = dest/'baseline.json'
                if args.reuse_baseline:
                    info = json.loads(meta.read_text())
                    if (info['commit'], info['source'], info['result'], info['strength']) != (
                            BASE, digest(source), digest(base_png), strength):
                        raise ValueError(f'stale baseline: {dest}')
                else:
                    elapsed = render(baseline, source, strength, base_png)
                    info = dict(commit=BASE, source=digest(source), result=digest(base_png),
                                strength=strength, seconds=elapsed)
                    meta.write_text(json.dumps(info)+'\n')
                if args.baseline_only:
                    continue
                r6_png = dest/'r6.png'
                if args.r6_output:
                    history = args.r6_output/source.stem/f'{strength:g}'
                    historical_meta = json.loads((history/'baseline.json').read_text())
                    for key in ('commit', 'source', 'strength', 'result'):
                        if historical_meta[key] != info[key]:
                            raise ValueError(f'R6 reference mismatch at {history}: {key}')
                    shutil.copyfile(history/'current.png', r6_png)
                else:
                    render(r6_script, source, strength, r6_png)
                elapsed = render(ROOT/'scripts/redraw.py', source, strength, current_png, keep_mask=True)
                images = []
                for path in (source, base_png, current_png):
                    with Image.open(path) as im:
                        images.append(im.convert('RGBA'))
                row = measure(images, source.stem == 'restyle-c' and images[0].size == (1125, 2000))
                with Image.open(r6_png) as r6_image, Image.open(dest/'debug_paint_structure.png') as mask:
                    row.update(comparison(images, r6_image.convert('RGBA'), mask))
                row['r6_sha256'] = digest(r6_png)
                row['baseline']['seconds'], row['current']['seconds'] = info['seconds'], elapsed
                row['time_ratio'] = elapsed/info['seconds']
                rows[f'{strength:g}'] = row
                panel(images, dest/'full.png')
                if source in sources and images[0].size == (1125, 2000):
                    for name, box in BOXES.items():
                        panel(images, dest/(name+'-2x.png'), box)
                print(source.stem, strength, 'measured', flush=True)
    if not args.baseline_only:
        save_metrics(summary, args.output/'metrics.json')


if __name__ == '__main__':
    main()
