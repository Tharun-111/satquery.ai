"""Core image workflows, independent of Streamlit and model downloads."""

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import warnings

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

SUPPORTED = ("png", "jpg", "jpeg", "tif", "tiff")
MAX_BYTES = 20 * 1024 * 1024
MAX_PIXELS = 8_000_000


@dataclass(frozen=True)
class Observation:
    name: str
    image: Image.Image
    source_format: str
    bands: int


def decode_observation(name: str, content: bytes) -> Observation:
    """Verify type and size and decode RGB pixels without saving the upload."""
    suffix = Path(name).suffix.lower().lstrip(".")
    if suffix not in SUPPORTED:
        raise ValueError("Choose a PNG, JPEG or TIFF image.")
    if not content or len(content) > MAX_BYTES:
        raise ValueError("Image must be nonempty and at most 20 MiB.")
    expected = {"jpg": "JPEG", "jpeg": "JPEG", "tif": "TIFF", "tiff": "TIFF", "png": "PNG"}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(content)) as original:
                if original.format != expected[suffix]:
                    raise ValueError("The file contents do not match its extension.")
                if original.width * original.height > MAX_PIXELS:
                    raise ValueError("Image exceeds 8 million pixels; export a smaller crop.")
                if getattr(original, "n_frames", 1) != 1:
                    raise ValueError("Only single-frame images are supported.")
                if original.format == "TIFF":
                    # Do not silently discard georeferencing or compare independently stretched bands.
                    tags = original.tag_v2
                    if any(tag in tags for tag in (33550, 33922, 34264, 34735, 34736, 34737, 42113)):
                        raise ValueError(
                            "This GeoTIFF contains spatial or nodata metadata. For this workflow, "
                            "export aligned 8-bit RGB PNGs on the same grid first."
                        )
                    sample_bits = tags.get(258, (8,))
                    if isinstance(sample_bits, int):
                        sample_bits = (sample_bits,)
                    if any(bit != 8 for bit in sample_bits):
                        raise ValueError("Export this TIFF as an 8-bit RGB image before analysis.")
                if original.mode not in {"L", "RGB", "RGBA", "LA", "P"}:
                    raise ValueError("Export the image as an 8-bit RGB PNG before analysis.")
                oriented = ImageOps.exif_transpose(original)
                if "A" in oriented.getbands() or "transparency" in oriented.info:
                    # Treat transparency as absent data, not as meaningful dark/bright pixels.
                    if oriented.convert("RGBA").getchannel("A").getextrema() != (255, 255):
                        raise ValueError("Export an image without transparent pixels before analysis.")
                return Observation(
                    Path(name).name, oriented.convert("RGB"), original.format, len(original.getbands())
                )
    except (Image.DecompressionBombError, Image.DecompressionBombWarning):
        raise ValueError("Image is too large; export a smaller crop.") from None
    except (UnidentifiedImageError, OSError, SyntaxError):
        raise ValueError("The image is corrupt or cannot be decoded.") from None


def image_statistics(observation: Observation) -> dict:
    rgb = np.asarray(observation.image)
    return {
        "mean_rgb": rgb.mean(axis=(0, 1)).round(2).tolist(),
        "std_rgb": rgb.std(axis=(0, 1)).round(2).tolist(),
        "width": observation.image.width,
        "height": observation.image.height,
    }


def compare_observations(before: Observation, after: Observation, threshold: int = 30) -> dict:
    """Compare equally sized, pre-aligned 8-bit images without resampling."""
    if before.image.size != after.image.size:
        raise ValueError("Image dimensions differ. Align and export both crops on the same pixel grid.")
    if not 1 <= threshold <= 255:
        raise ValueError("Threshold must be between 1 and 255.")
    left, right = np.asarray(before.image), np.asarray(after.image)
    # Largest channel change catches equal-brightness color changes.
    difference = np.abs(left.astype(np.int16) - right.astype(np.int16)).max(axis=-1)
    mask = difference >= threshold
    overlay = right.copy()
    overlay[mask] = (
        right[mask].astype(np.uint16) * 5 + np.array([255, 0, 0], dtype=np.uint16) * 3
    ) // 8
    changed = int(mask.sum())
    return {
        "changed_pixels": changed,
        "total_pixels": int(mask.size),
        "change_percentage": changed / mask.size * 100,
        "overlay": Image.fromarray(overlay),
        "mask": Image.fromarray(mask.astype(np.uint8) * 255),
    }


def png_bytes(image: Image.Image) -> bytes:
    output = BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def demo_observations() -> tuple[Observation, Observation]:
    """Artificial, pre-aligned images for reproducible testing/demo."""
    before = np.full((96, 96, 3), (97, 123, 82), dtype=np.uint8)
    before[:, :22] = (37, 78, 128)
    after = before.copy()
    after[32:64, 22:46] = (37, 78, 128)
    return tuple(
        Observation(name, Image.fromarray(array), "Synthetic PNG", 3)
        for name, array in (("before-demo.png", before), ("after-demo.png", after))
    )
