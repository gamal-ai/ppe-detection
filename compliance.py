"""Conservative PPE association and visibility-aware compliance decisions."""
from dataclasses import dataclass
import re
from typing import Iterable

from config import CLASS_ALIASES, HELMET_CONFIDENCE, MIN_PERSON_HEIGHT, VEST_CONFIDENCE
from detection import Detection


def _key(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def semantic_class(class_name: str) -> str | None:
    name = _key(class_name)
    for semantic, aliases in CLASS_ALIASES.items():
        if name in {_key(alias) for alias in aliases}:
            return semantic
    return None


@dataclass(frozen=True)
class WorkerAssessment:
    worker: Detection
    worker_id: int | None
    status: str
    missing_items: tuple[str, ...]
    uncertain_items: tuple[str, ...]
    has_helmet: bool
    has_vest: bool
    helmet_visible: bool
    vest_visible: bool

    @property
    def is_potential_violation(self) -> bool:
        return bool(self.missing_items)


# def _inside_person(candidate: Detection, person: Detection, frame_width: int, kind: str) -> bool:
#     cx, cy = candidate.center
#     px, py = person.center
#     width, height = person.width, person.height
#     if width <= 0 or height <= 0:
#         return False
#     horizontal_margin = width * 0.12
#     if cx < person.x1 - horizontal_margin or cx > person.x2 + horizontal_margin:
#         return False
#     relative_y = (cy - person.y1) / height
#     if kind == "helmet":
#         return -0.08 <= relative_y <= 0.42 and abs(cx - px) <= width * 0.48
#     return 0.22 <= relative_y <= 0.86 and abs(cx - px) <= width * 0.55


def _inside_person(
    candidate: Detection,
    person: Detection,
    frame_width: int,
    kind: str
) -> bool:

    cx, cy = candidate.center

    width = person.width
    height = person.height

    if width <= 0 or height <= 0:
        return False

    # Check horizontal alignment with the worker
    person_center_x = (person.x1 + person.x2) / 2

    if abs(cx - person_center_x) > width * 0.45:
        return False

    # Calculate candidate position relative to worker
    relative_y = (cy - person.y1) / height

    if kind == "helmet":
        # Allow helmet boxes slightly above the person box
        return -0.35 <= relative_y <= 0.35

    elif kind == "vest":
        return 0.18 <= relative_y <= 0.88

    return False

def evaluate_workers(
    detections: Iterable[Detection],
    frame_shape: tuple[int, ...],
    helmet_confidence: float = HELMET_CONFIDENCE,
    vest_confidence: float = VEST_CONFIDENCE,
    min_person_height: int = MIN_PERSON_HEIGHT,
) -> list[WorkerAssessment]:
    """Associate PPE boxes to people and avoid violations when a region is unclear."""
    detections = list(detections)
    frame_height, frame_width = int(frame_shape[0]), int(frame_shape[1])
    people = [d for d in detections if semantic_class(d.class_name) == "person"]
    helmets = [
        d for d in detections
        if semantic_class(d.class_name) == "helmet" and d.confidence >= helmet_confidence
    ]
    vests = [
        d for d in detections
        if semantic_class(d.class_name) == "vest" and d.confidence >= vest_confidence
    ]
    heads = [
        d for d in detections
        if semantic_class(d.class_name) == "head" and d.confidence >= min(helmet_confidence, vest_confidence)
    ]

    assessments = []
    for index, person in enumerate(people, start=1):
        person_id = person.track_id
        if person_id is None:
            person_id = index
        height = person.height
        width = person.width
        clipped_top = person.y1 <= 1
        clipped_left = person.x1 <= 1
        clipped_right = person.x2 >= frame_width - 1
        head_box_seen = any(
            _inside_person(head, person, frame_width, "helmet") for head in heads
        )
        has_helmet = any(
            _inside_person(item, person, frame_width, "helmet") for item in helmets
        )
        has_vest = any(
            _inside_person(item, person, frame_width, "vest") for item in vests
        )

        # A visible head annotation or a sufficiently large, uncropped upper body
        # is the minimum evidence needed to call a helmet missing.
        helmet_visible = head_box_seen or (
            height >= min_person_height
            and width >= 28
            and not clipped_top
            and person.y1 + 0.45 * height < frame_height
        )
        # The torso must be large enough and within the frame before a missing
        # vest can be recorded.
        vest_visible = (
            height >= min_person_height
            and width >= 28
            and person.y1 + 0.18 * height >= 0
            and person.y1 + 0.84 * height <= frame_height
            and not (clipped_left and clipped_right)
        )

        missing = []
        uncertain = []
        if not has_helmet:
            if helmet_visible:
                missing.append("Helmet")
            else:
                uncertain.append("Helmet")
        if not has_vest:
            if vest_visible:
                missing.append("Safety Vest")
            else:
                uncertain.append("Safety Vest")

        if missing == ["Helmet", "Safety Vest"]:
            status = "Potential Critical Violation"
        elif missing == ["Helmet"]:
            status = "Missing Helmet"
        elif missing == ["Safety Vest"]:
            status = "Missing Safety Vest"
        elif uncertain:
            status = "Uncertain"
        else:
            status = "Compliant"

        assessments.append(
            WorkerAssessment(
                worker=person,
                worker_id=person.track_id,
                status=status,
                missing_items=tuple(missing),
                uncertain_items=tuple(uncertain),
                has_helmet=has_helmet,
                has_vest=has_vest,
                helmet_visible=helmet_visible,
                vest_visible=vest_visible,
            )
        )
    return assessments


def violation_type(assessment: WorkerAssessment) -> str | None:
    if not assessment.missing_items:
        return None
    return " + ".join(assessment.missing_items)
