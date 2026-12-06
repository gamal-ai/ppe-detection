"""Project configuration and paths."""
import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
MODEL_PATH = Path(os.environ.get("PPE_MODEL_PATH", ROOT_DIR / "models" / "best.pt"))
DATABASE_PATH = Path(os.environ.get("PPE_DATABASE_PATH", ROOT_DIR / "database" / "ppe.db"))
OUTPUT_DIR = Path(os.environ.get("PPE_OUTPUT_DIR", ROOT_DIR / "outputs"))
IMAGE_OUTPUT_DIR = OUTPUT_DIR / "images"
VIDEO_OUTPUT_DIR = OUTPUT_DIR / "videos"
EVIDENCE_DIR = OUTPUT_DIR / "violations"

# Adjust these aliases to match dataset/data.yaml. SH17 commonly uses the
# documented names Person, Head, Helmet, and Safety-vest.
# CLASS_ALIASES = {
#     "person": {"person", "worker", "workers"},
#     "head": {"head"},
#     "helmet": {"helmet", "hardhat", "hard_hat", "safetyhelmet", "safety_helmet"},
#     "vest": {"safetyvest", "safety_vest", "vest", "highvisibilityvest", "hi_vis_vest"},
# }

CLASS_ALIASES = {
    "person": {"person", "worker", "workers"},
    "head": {"head"},
    "helmet": {
        "helmet",
        "hardhat",
        "hard_hat",
        "safetyhelmet",
        "safety_helmet",
        "whitehelmet",
        "white_helmet",
        "yellowhelmet",
        "yellow_helmet",
        "bluehelmet",
        "blue_helmet",
        "redhelmet",
        "red_helmet",
    },
    "vest": {"safetyvest", "safety_vest", "vest", "highvisibilityvest", "hi_vis_vest"},
}

DETECTION_CONFIDENCE = float(os.environ.get("PPE_CONFIDENCE", "0.35"))
HELMET_CONFIDENCE = float(os.environ.get("PPE_HELMET_CONFIDENCE", "0.35"))
VEST_CONFIDENCE = float(os.environ.get("PPE_VEST_CONFIDENCE", "0.35"))
MIN_PERSON_HEIGHT = int(os.environ.get("PPE_MIN_PERSON_HEIGHT", "100"))
VIOLATION_COOLDOWN_SECONDS = int(os.environ.get("PPE_VIOLATION_COOLDOWN", "30"))
VIDEO_FRAME_STRIDE = int(os.environ.get("PPE_VIDEO_FRAME_STRIDE", "1"))
DEFAULT_IMAGE_SIZE = int(os.environ.get("PPE_IMAGE_SIZE", "640"))
