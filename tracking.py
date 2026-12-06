"""Video tracking, annotation, evidence capture, and stream processing."""
from datetime import datetime
from pathlib import Path
import uuid
from typing import Callable

import cv2
import numpy as np

from compliance import WorkerAssessment, evaluate_workers, violation_type
from config import (
    ROOT_DIR,
    VIDEO_FRAME_STRIDE,
    VIDEO_OUTPUT_DIR,
    VIOLATION_COOLDOWN_SECONDS,
)
from detection import Detection, PPEDetector
from utils import save_evidence


COLORS = {
    "Compliant": (40, 180, 70),
    "Missing Helmet": (30, 80, 235),
    "Missing Safety Vest": (30, 80, 235),
    "Potential Critical Violation": (20, 20, 235),
    "Uncertain": (160, 160, 160),
}


def _label_for(assessment: WorkerAssessment) -> str:
    worker_id = assessment.worker_id
    prefix = f"Worker {worker_id}" if worker_id is not None else "Worker"
    return f"{prefix} | {assessment.status}"


def annotate_frame(
    frame: np.ndarray,
    detections: list[Detection],
    assessments: list[WorkerAssessment],
) -> np.ndarray:
    annotated = frame.copy()
    assessment_by_box = {id(item.worker): item for item in assessments}
    # Detection records are immutable, so use their object identity within this frame.
    for item in detections:
        assessment = assessment_by_box.get(id(item))
        if assessment:
            color = COLORS.get(assessment.status, (0, 180, 255))
            label = _label_for(assessment)
        else:
            label = f"{item.class_name} {item.confidence:.2f}"
            color = (80, 200, 230)
        x1, y1, x2, y2 = map(int, (item.x1, item.y1, item.x2, item.y2))
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        text_y = max(18, y1 - 7)
        cv2.putText(
            annotated,
            label,
            (x1, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2,
            cv2.LINE_AA,
        )
    return annotated


def _worker_key(worker_id: int | None, index: int) -> str:
    return f"track:{worker_id}" if worker_id is not None else f"untracked:{index}"


def update_observation_map(
    target: dict[str, dict],
    assessments: list[WorkerAssessment],
) -> None:
    for index, assessment in enumerate(assessments, start=1):
        key = _worker_key(assessment.worker_id, index)
        target[key] = {
            "worker_key": key,
            "worker_id": assessment.worker_id,
            "status": assessment.status,
        }


def persist_assessments(
    database,
    annotated_frame: np.ndarray,
    assessments: list[WorkerAssessment],
    source_type: str,
    session_id: str,
) -> int:
    saved = 0
    for index, assessment in enumerate(assessments, start=1):
        kind = violation_type(assessment)
        worker_key = _worker_key(assessment.worker_id, index)
        if not kind:
            continue
        record_id = database.record_violation(
            worker_id=assessment.worker_id,
            violation_type=kind,
            confidence=assessment.worker.confidence,
            source_type=source_type,
            session_id=session_id,
            worker_key=worker_key,
            evidence_path_factory=lambda image=annotated_frame, source=source_type: save_evidence(image, source),
            cooldown_seconds=VIOLATION_COOLDOWN_SECONDS,
        )
        if record_id is not None:
            saved += 1
    return saved


def process_image(
    image: np.ndarray,
    detector: PPEDetector,
    database,
    session_id: str,
) -> tuple[np.ndarray, list[Detection], list[WorkerAssessment]]:
    detections = detector.predict(image)
    assessments = evaluate_workers(detections, image.shape)
    annotated = annotate_frame(image, detections, assessments)
    observations: dict[str, dict] = {}
    update_observation_map(observations, assessments)
    database.save_observations(session_id, observations.values())
    persist_assessments(database, annotated, assessments, "Image", session_id)
    database.finish_session(session_id, frames_processed=1, workers_detected=len(assessments))
    return annotated, detections, assessments


def process_video(
    input_path: str | Path,
    output_path: str | Path,
    detector: PPEDetector,
    database,
    session_id: str,
    progress_callback: Callable[[float], None] | None = None,
    frame_stride: int = VIDEO_FRAME_STRIDE,
) -> dict:
    """Process a video with ByteTrack and save an annotated MP4."""
    input_path = Path(input_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        raise ValueError("OpenCV could not open the uploaded video.")
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    if not np.isfinite(fps) or fps < 1:
        fps = 24.0

    writer = None
    frame_index = 0
    frames_written = 0
    workers: dict[str, dict] = {}
    violations_saved = 0
    stride = max(1, int(frame_stride))
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frame_index += 1
            if (frame_index - 1) % stride != 0:
                continue
            detections = detector.track(frame)
            assessments = evaluate_workers(detections, frame.shape)
            update_observation_map(workers, assessments)
            annotated = annotate_frame(frame, detections, assessments)
            violations_saved += persist_assessments(
                database, annotated, assessments, "Video", session_id
            )
            if writer is None:
                height, width = annotated.shape[:2]
                writer = cv2.VideoWriter(
                    str(output_path),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    fps,
                    (width, height),
                )
                if not writer.isOpened():
                    raise RuntimeError("OpenCV could not create the processed MP4 file.")
            writer.write(annotated)
            frames_written += 1
            if progress_callback and total_frames:
                progress_callback(min(1.0, frame_index / total_frames))
    finally:
        capture.release()
        if writer is not None:
            writer.release()

    database.save_observations(session_id, workers.values())
    database.finish_session(
        session_id,
        frames_processed=frame_index,
        workers_detected=len(workers),
    )
    if frames_written == 0:
        raise ValueError("The uploaded video did not contain any readable frames.")
    return {
        "output_path": output_path,
        "frames_processed": frame_index,
        "frames_written": frames_written,
        "workers_detected": len(workers),
        "violations_saved": violations_saved,
        "duration_seconds": frames_written / fps,
    }


def default_video_output(original_name: str) -> Path:
    VIDEO_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = Path(original_name).stem.replace(" ", "_")[:60] or "video"
    return VIDEO_OUTPUT_DIR / f"{stem}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}.mp4"
