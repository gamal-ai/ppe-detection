"""Image, upload, path, and annotation helpers."""
from datetime import datetime
from pathlib import Path
import re
import uuid

import cv2
import numpy as np
from PIL import Image

from config import EVIDENCE_DIR, IMAGE_OUTPUT_DIR, ROOT_DIR, VIDEO_OUTPUT_DIR


def decode_image(data: bytes) -> np.ndarray:
    encoded = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("The uploaded file could not be decoded as an image.")
    return image


def bgr_to_pil(image: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))


def safe_filename(name: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(name).stem).strip("._")
    return stem[:80] or "upload"


def save_upload(data: bytes, original_name: str, folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    destination = folder / f"{safe_filename(original_name)}_{uuid.uuid4().hex[:8]}{Path(original_name).suffix.lower()}"
    destination.write_bytes(data)
    return destination


def save_evidence(image: np.ndarray, source_type: str) -> str | None:
    day_dir = EVIDENCE_DIR / datetime.now().strftime("%Y-%m-%d")
    day_dir.mkdir(parents=True, exist_ok=True)
    suffix = source_type.lower()
    path = day_dir / f"{suffix}_{uuid.uuid4().hex[:10]}.jpg"
    success = cv2.imwrite(str(path), image, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not success:
        return None
    return str(path.relative_to(ROOT_DIR))


def resolve_project_path(value: str | Path | None) -> Path | None:
    if not value:
        return None
    path = Path(value)
    if not path.is_absolute():
        path = ROOT_DIR / path
    return path.resolve()



def save_annotated_image(image: np.ndarray, original_name: str) -> Path:
    IMAGE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = IMAGE_OUTPUT_DIR / (
        f"{safe_filename(original_name)}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_"
        f"{uuid.uuid4().hex[:6]}.jpg"
    )
    if not cv2.imwrite(str(path), image, [int(cv2.IMWRITE_JPEG_QUALITY), 92]):
        raise OSError("Could not save the annotated image.")
    return path

def ensure_output_dirs() -> None:
    for folder in (IMAGE_OUTPUT_DIR, VIDEO_OUTPUT_DIR, EVIDENCE_DIR):
        folder.mkdir(parents=True, exist_ok=True)
