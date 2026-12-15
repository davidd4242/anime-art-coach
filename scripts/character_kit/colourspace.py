"""sRGB ↔ linear RGB ↔ CIELAB D65 for straight, unassociated RGB(A)."""

from __future__ import annotations

import ctypes as ct
import struct
import zlib
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageCms, ImageOps

# IEC sRGB primaries with a D65 reference white. Using the matrix row sums as
# the white keeps every neutral on the L* axis, including after an inverse.
RGB_XYZ = np.array(
    [[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]],
    np.float64,
)
NORMAL = RGB_XYZ / RGB_XYZ.sum(1, keepdims=True)
INVERSE = np.linalg.inv(NORMAL)
D = 6 / 29


def unit(array):
    a = np.asarray(array)
    if a.dtype.kind == "u" and a.itemsize in (1, 2):
        return a.astype(np.float32) / np.iinfo(a.dtype).max
    if a.dtype.kind != "f":
        raise TypeError("Supply uint8, uint16 or floating values in [0,1]")
    if not np.isfinite(a).all() or np.any((a < 0) | (a > 1)):
        raise ValueError("Nonfinite or out-of-range colour data")
    return a.astype(np.float64 if a.itemsize > 4 else np.float32, copy=False)


def decode(a):
    a = unit(a)
    return np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)


def encode(x):
    x = unit(x)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)


def reduced(rgba, side):
    """Area reduction of premultiplied linear RGB. Hidden colours have no weight."""
    h, w = rgba.shape[:2]
    if not side or side >= max(w, h):
        return rgba
    size = tuple(max(1, round(x * side / max(w, h))) for x in (w, h))
    alpha = unit(rgba[:, :, 3])
    coverage = cv2.resize(alpha, size, interpolation=cv2.INTER_AREA)
    result = np.zeros(coverage.shape + (4,), rgba.dtype)
    peak = np.iinfo(rgba.dtype).max
    for j in range(3):
        channel = cv2.resize(decode(rgba[:, :, j]) * alpha, size, interpolation=cv2.INTER_AREA)
        value = np.clip(channel / np.maximum(coverage, 1e-8), 0, 1)
        result[:, :, j] = np.rint(encode(value) * peak)
    result[:, :, 3] = np.rint(coverage.clip(0, 1) * peak)
    return result


def convert_tensor(image, *, source, target, channel_axis=-1):
    """NumPy RGB or RGBA with explicit channel axis. Never gamma-transform alpha."""
    if source not in ("srgb", "linear") or target not in ("srgb", "linear"):
        raise ValueError("Declare srgb or linear")
    f = unit(image)
    if not 2 <= f.ndim <= 4 or not -f.ndim <= channel_axis < f.ndim or f.shape[channel_axis] not in (3, 4):
        raise ValueError("Expected an explicit RGB or RGBA channel axis")
    data = np.moveaxis(f, channel_axis, -1).copy()
    if source != target:
        data[..., :3] = (decode if source == "srgb" else encode)(data[..., :3])
    return np.moveaxis(data, -1, channel_axis)


def linear_mix(left, right, opacity):
    """Blend two straight sRGB colour arrays at unit weights in linear light."""
    a, b = decode(left), decode(right)
    if a.shape != b.shape or a.shape[-1] != 3:
        raise ValueError("Mismatched RGB layers")
    w = unit(np.asarray(opacity, dtype="f"))
    if w.ndim and w.shape != a.shape[:-1]:
        raise ValueError("Incorrect opacity shape")
    return encode(np.clip(a + (b - a) * w[..., None], 0, 1))


def lab(linear):
    """CIELAB relative to D65. Input must already be linear."""
    rgb = unit(linear)
    if rgb.shape[-1] != 3:
        raise ValueError("Expected RGB")
    xyz = np.einsum("...c,kc->...k", rgb, NORMAL.astype(rgb.dtype))
    f = np.where(xyz > D**3, np.cbrt(xyz), xyz / (3 * D * D) + 4 / 29)
    x, y, z = np.moveaxis(f, -1, 0)
    return np.stack((116 * y - 16, 500 * (x - y), 200 * (y - z)), axis=-1)


def from_lab(values):
    """Return unclipped linear RGB. Out-of-gamut results must be resolved explicitly."""
    xyz = np.asarray(values)
    if xyz.shape[-1] != 3 or xyz.dtype.kind != "f" or not np.isfinite(xyz).all():
        raise ValueError("Expected finite floating Lab triplets")
    L, a, b = np.moveaxis(xyz, -1, 0)
    y = (L + 16) / 116
    p = np.stack((y + a / 500, y, y - b / 200), axis=-1)
    xyz = np.where(p > D, p**3, 3 * D**2 * (p - 4 / 29))
    return np.einsum("...c,kc->...k", xyz, INVERSE.astype(xyz.dtype))


def gamut(values):
    """Find the first in-gamut chroma on a fixed-L*, fixed-hue ray."""
    v = np.asarray(values)
    if (v[..., 0] < -1e-4).any() or (v[..., 0] > 100.0001).any():
        raise ValueError("Lightness must lie in [0,100]")
    rgb = from_lab(v)

    def valid(a):
        return np.all((a >= -1.0e-6) & (a <= 1.000001), axis=-1)

    need = ~valid(rgb)
    if need.any():
        target = v[need].copy()
        tmp = target.copy()
        low = np.zeros(len(target), v.dtype)
        high = np.ones_like(low)
        for _ in range(16):
            factor = 0.5 * (low + high)
            tmp[:, 1:] = target[:, 1:] * factor[:, None]
            ok = valid(from_lab(tmp))
            low = np.where(ok, factor, low)
            high = np.where(ok, high, factor)
        tmp[:, 1:] = target[:, 1:] * low[:, None]
        rgb[need] = from_lab(tmp)
    return np.clip(rgb, 0, 1), need


@dataclass
class Raster:
    rgba: np.ndarray
    has_alpha: bool
    metadata: dict

    def save(self, path, pixels=None):
        rgba = self.rgba if pixels is None else pixels
        if rgba.shape != self.rgba.shape or rgba.dtype != self.rgba.dtype:
            raise ValueError("Output shape or bit depth changed")
        if not np.array_equal(self.rgba[:, :, 3], rgba[:, :, 3]):
            raise ValueError("Alpha was changed by a colour operation")
        save_srgb(path, rgba if self.has_alpha else rgba[:, :, :3])


def _untagged(meta, space, require_profile):
    if space not in ("auto", "linear", "srgb"):
        raise ValueError("Unknown input colour space")
    if meta.get("srgb") is not None:
        if space == "linear":
            raise ValueError("PNG declares sRGB, cannot force linear")
        return "srgb", "png_srgb"
    gamma = meta.get("gamma")
    primaries = meta.get("chromaticity")
    if space != "auto":
        return space, "explicit"
    if primaries is not None and not np.allclose(
        primaries, (0.3127, 0.329, 0.64, 0.33, 0.3, 0.6, 0.15, 0.06), atol=0.001
    ):
        raise ValueError("Non-sRGB primaries require a valid ICC profile")
    if gamma is not None:
        if abs(gamma - 1) < 0.0002:
            return "linear", "linear_gamma"
        if abs(gamma - 0.45455) < 0.0003:
            return "srgb", "png_gamma_srgb_assumption"
        raise ValueError("Ambiguous gamma. Declare the input transfer explicitly or embed ICC")
    if require_profile:
        raise ValueError("Missing colour metadata. Declare the input colour space")
    return "srgb", "untagged_assumed_srgb"


def _icc16(data, profile_bytes, profile):
    """Convert RGB16/Gray16 without routing the samples through Pillow's RGB8 mode.

    Reuse the LittleCMS library linked by Pillow. TYPE_RGB_16 describes
    native-endian interleaved data. Alpha is handled separately by the caller.
    """
    colour = profile.profile.xcolor_space.strip()
    if colour not in ("RGB", "GRAY"):
        raise ValueError("16-bit PNG needs an RGB or grayscale ICC profile")
    try:
        cms = ct.CDLL(ImageCms.core.__file__)
        ptr, u32 = ct.c_void_p, ct.c_uint32

        def bind(name, returns, *args):
            func = getattr(cms, name)
            func.argtypes = args
            func.restype = returns
            return func

        open_profile = bind("cmsOpenProfileFromMem", ptr, ct.c_char_p, u32)
        srgb = bind("cmsCreate_sRGBProfile", ptr)
        create = bind("cmsCreateTransform", ptr, ptr, u32, ptr, u32, u32, u32)
        do = bind("cmsDoTransform", None, ptr, ptr, ptr, u32)
        delete = bind("cmsDeleteTransform", None, ptr)
        close = bind("cmsCloseProfile", ct.c_int, ptr)
    except (OSError, AttributeError, TypeError) as error:
        raise ValueError(
            "Pillow's LittleCMS entry points are unavailable. Convert this ICC image to 16-bit sRGB PNG first."
        ) from error
    if data.dtype != np.uint16 or not data.flags.writeable or data.ndim != 3 or data.shape[2] != 4:
        raise ValueError("Expected native 16-bit RGBA data")
    source = dest = handle = None
    rgb16 = (4 << 16) | (3 << 3) | 2
    grey16 = (3 << 16) | (1 << 3) | 2
    try:
        source = open_profile(profile_bytes, len(profile_bytes))
        dest = srgb()
        if not source or not dest:
            raise ValueError("Cannot read 16-bit ICC profile")
        handle = create(source, grey16 if colour == "GRAY" else rgb16, dest, rgb16, 0, 0)
        if not handle:
            raise ValueError("Cannot create a colour transform for this ICC profile")
        for row in range(0, len(data), 128):
            part = data[row : row + 128]
            samples = np.ascontiguousarray(part[:, :, 0] if colour == "GRAY" else part[:, :, :3])
            out = np.empty((*part.shape[:2], 3), dtype=np.uint16)
            do(handle, samples.ctypes.data, out.ctypes.data, part.shape[0] * part.shape[1])
            part[:, :, :3] = out
    finally:
        if handle:
            delete(handle)
        if dest:
            close(dest)
        if source:
            close(source)


def _orient_16(pixels, orientation):
    if orientation in (5, 6, 7, 8):
        pixels = pixels.transpose(1, 0, 2)
    if orientation in (2, 3, 6, 7):
        pixels = pixels[:, ::-1]
    if orientation in (3, 4, 7, 8):
        pixels = pixels[::-1]
    return np.ascontiguousarray(pixels)


def _same_srgb(profile, standard):
    # Ignore only the creation stamp and profile ID. Profile names alone
    # cannot establish equivalence. Keep all colour tags and rendering data.
    def identity(data):
        return data[:24] + data[36:84] + data[100:]

    return identity(profile.tobytes()) == identity(standard.tobytes())


def load(path, space="auto", require_profile=False):
    """Normalize to tagged sRGB on output. Never silently discard source precision."""
    path = Path(path)
    if space not in ("auto", "linear", "srgb"):
        raise ValueError("Unknown input colour space")
    with Image.open(path) as src:
        orientation = src.getexif().get(274, 1)
        meta = src.info.copy()
        alpha = "A" in src.getbands() or "transparency" in meta
        icc = meta.get("icc_profile")
        if src.format == "PNG":
            with path.open("rb") as f:
                bit_depth = f.read(25)[24]
        elif src.mode.startswith("I;16"):
            raise ValueError("Use PNG to preserve 16-bit channel data")
        else:
            bit_depth = 8
        if getattr(src, "n_frames", 1) > 1:
            raise ValueError("Use a still image")
        if bit_depth == 16:
            raw = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_UNCHANGED)
            if raw is None or raw.dtype != np.uint16:
                raise ValueError("Could not preserve native precision")
            if raw.ndim == 2:
                raw = np.repeat(raw[:, :, None], 3, axis=2)
            if raw.shape[2] not in (3, 4):
                raise ValueError("Unsupported PNG channels")
            if alpha and raw.shape[2] != 4:
                raise ValueError("Unsupported 16-bit transparency")
            alpha = raw.shape[2] == 4
            data = cv2.cvtColor(raw, cv2.COLOR_BGRA2RGBA if alpha else cv2.COLOR_BGR2RGBA)
            data = _orient_16(data, orientation)
        else:
            pic = ImageOps.exif_transpose(src)
            if pic.mode == "CMYK" and not icc:
                raise ValueError("CMYK input needs a profile")
            if pic.mode not in ("1", "L", "LA", "RGB", "RGBA", "P", "CMYK", "RGBX"):
                raise ValueError("Unsupported colour space or precision")
            data = np.array(pic.convert("RGBA"))
        if icc:
            if space == "linear":
                raise ValueError("ICC specifies its own transfer")
            try:
                profile = ImageCms.ImageCmsProfile(BytesIO(icc))
                standard = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB"))
                if _same_srgb(profile, standard):
                    if src.mode not in ("RGB", "RGBA", "P", "RGBX"):
                        raise ValueError("RGB colour profile on non-RGB image")
                elif bit_depth == 16:
                    _icc16(data, icc, profile)
                else:
                    src_img = (
                        pic
                        if pic.mode in ("L", "CMYK", "RGB")
                        else pic.convert("L" if pic.mode == "LA" else "RGB")
                    )
                    result = ImageCms.profileToProfile(src_img, profile, standard, outputMode="RGB")
                    data[:, :, :3] = np.asarray(result)
                origin = "icc_" + ImageCms.getProfileName(profile).strip()
            except (ImageCms.PyCMSError, OSError, TypeError) as err:
                raise ValueError("Invalid or unsupported ICC profile") from err
        else:
            tf, origin = _untagged(meta, space, require_profile)
            if tf == "linear":
                limit = np.iinfo(data.dtype).max
                for j in range(0, len(data), 256):
                    part = data[j : j + 256, :, :3]
                    part[:] = np.rint(encode(part) * limit).astype(data.dtype)
    metadata = {
        "source": origin,
        "working": "linear RGB / D65 Lab",
        "output": "sRGB",
        "bits": data.itemsize * 8,
    }
    if origin == "explicit":
        metadata["declared"] = space
    return Raster(data, alpha, metadata)


def png_srgb(data):
    """Encode a tagged PNG with exact integer RGB(A) samples, also for OpenRaster."""
    if data.ndim != 3 or data.shape[2] not in (3, 4) or data.dtype not in (np.uint8, np.uint16):
        raise ValueError("Expected RGB or RGBA integer samples")
    cv = cv2.cvtColor(data, cv2.COLOR_RGBA2BGRA if data.shape[2] == 4 else cv2.COLOR_RGB2BGR)
    ok, stream = cv2.imencode(".png", cv, [cv2.IMWRITE_PNG_COMPRESSION, 4])
    if not ok:
        raise OSError("PNG encoding failed")
    png = stream.tobytes()

    def chunk(key, data):
        return struct.pack(">I", len(data)) + key + data + struct.pack(">I", zlib.crc32(key + data))

    tagged = chunk(b"sRGB", b"\0") + chunk(b"gAMA", struct.pack(">I", 45455))
    return png[:33] + tagged + png[33:]


def save_srgb(path, data):
    """Write a new image without replacing an existing source."""
    encoded = png_srgb(data)
    with Path(path).open("xb") as f:
        f.write(encoded)
