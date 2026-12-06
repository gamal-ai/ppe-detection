"""Streamlit dashboard for PPE detection and safety monitoring."""
from datetime import datetime
import hashlib
import tempfile
import threading
import uuid
from pathlib import Path

import av
import cv2
import pandas as pd
import plotly.express as px
import streamlit as st
from streamlit_webrtc import webrtc_streamer

from analytics import analytics_summary, observations_frame, violations_frame, violations_over_time
from compliance import evaluate_workers
from config import (
    CLASS_ALIASES,
    DATABASE_PATH,
    MODEL_PATH,
    ROOT_DIR,
    VIOLATION_COOLDOWN_SECONDS,
)
from database import Database
from detection import PPEDetector
from reports import export_csv, export_pdf
from tracking import (
    annotate_frame,
    default_video_output,
    persist_assessments,
    process_image,
    process_video,
    update_observation_map,
)
from utils import bgr_to_pil, decode_image, resolve_project_path, save_annotated_image


st.set_page_config(
    page_title="Smart PPE Safety Monitor",
    page_icon="🦺",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner=False)
def _load_detector(weights_path: str) -> PPEDetector:
    return PPEDetector(weights_path)


@st.cache_resource(show_spinner=False)
def _load_database(database_path: str) -> Database:
    return Database(database_path)


def get_database() -> Database:
    return _load_database(str(DATABASE_PATH.resolve()))


def detector_state() -> tuple[PPEDetector | None, str | None]:
    path = Path(MODEL_PATH).expanduser().resolve()
    if not path.is_file():
        return None, f"Trained weights are missing: {path}"
    try:
        return _load_detector(str(path)), None
    except Exception as exc:
        return None, f"Could not load the YOLO model: {exc}"


def format_percentage(value) -> str:
    return "—" if value is None else f"{value:.1f}%"


def render_overview(database: Database) -> None:
    st.title("Smart PPE Safety Monitor")
    st.write(
        "Review workplace PPE detections, potential violations, and monitoring activity. "
        "Worker IDs are temporary tracking labels and do not identify people."
    )
    summary = database.summary()
    columns = st.columns(4)
    columns[0].metric("Workers observed", summary["total_workers"])
    columns[1].metric("Potential violations", summary["total_violations"])
    columns[2].metric("Compliance rate", format_percentage(summary["compliance_rate"]))
    columns[3].metric("Monitoring sessions", summary["total_sessions"])

    records = database.get_violations(limit=200)
    frame = violations_frame(records)
    if frame.empty:
        st.info("No potential violations have been recorded yet.")
    else:
        by_type = frame["violation_type"].value_counts().rename_axis("Violation type").reset_index(name="Count")
        st.subheader("Recent potential violations")
        st.plotly_chart(
            px.bar(by_type, x="Violation type", y="Count", color="Violation type"),
            use_container_width=True,
        )
        st.dataframe(
            frame[["timestamp", "worker_id", "violation_type", "source_type", "confidence"]].head(10),
            use_container_width=True,
            hide_index=True,
        )
    if not Path(MODEL_PATH).is_file():
        st.warning(
            "Detection pages are ready, but inference needs trained weights at models/best.pt. "
            "See the README and training notebooks to prepare SH17 and train a model."
        )


def render_image_detection(database: Database) -> None:
    st.title("Image Detection")
    st.write("Upload an image to detect workers and PPE. Low-visibility cases remain Uncertain.")
    uploaded = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png", "bmp", "webp"], key="image_upload")
    if uploaded is None:
        return
    image_bytes = uploaded.getvalue()
    digest = hashlib.sha256(image_bytes).hexdigest()
    if st.session_state.get("image_digest") != digest:
        st.session_state["image_digest"] = digest
        st.session_state.pop("image_result", None)
    if st.button("Analyze image", type="primary"):
        detector, error = detector_state()
        if error:
            st.error(error)
            return
        try:
            image = decode_image(image_bytes)
            session_id = database.start_session("Image")
            annotated, detections, assessments = process_image(
                image, detector, database, session_id
            )
            annotated_path = save_annotated_image(annotated, uploaded.name)
            st.session_state["image_result"] = {
                "digest": digest,
                "image": annotated,
                "image_path": annotated_path,
                "detections": detections,
                "assessments": assessments,
            }
        except Exception as exc:
            st.exception(exc)
    result = st.session_state.get("image_result")
    if not result or result["digest"] != digest:
        return
    left, right = st.columns([1.25, 1])
    left.image(bgr_to_pil(result["image"]), caption="Annotated image", use_container_width=True)
    left.download_button(
        "Download annotated image",
        data=Path(result["image_path"]).read_bytes(),
        file_name=Path(result["image_path"]).name,
        mime="image/jpeg",
        key=f"download_image_{digest[:12]}",
    )
    left.caption(f"Saved to {result['image_path']}")
    assessments = result["assessments"]
    if not assessments:
        right.info("No worker boxes were found. Confirm the model class mapping and confidence threshold.")
    else:
        rows = []
        for item in assessments:
            rows.append(
                {
                    "Worker ID": item.worker_id if item.worker_id is not None else "Image worker",
                    "Status": item.status,
                    "Helmet detected": item.has_helmet,
                    "Vest detected": item.has_vest,
                    "Uncertain items": ", ".join(item.uncertain_items) or "None",
                    "Confidence": round(item.worker.confidence, 3),
                }
            )
        right.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        potential = [item for item in assessments if item.is_potential_violation]
        if potential:
            right.warning(f"{len(potential)} worker assessment(s) show potential missing PPE.")
        if any(item.status == "Uncertain" for item in assessments):
            right.caption("Uncertain means a required body region was not visible enough to judge.")
    detections = result["detections"]
    st.subheader("Detections")
    if detections:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Class": item.class_name,
                        "Confidence": round(item.confidence, 3),
                        "Box": f"({item.x1:.0f}, {item.y1:.0f}) – ({item.x2:.0f}, {item.y2:.0f})",
                    }
                    for item in detections
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("The model returned no detections for this image.")


def render_video_monitoring(database: Database) -> None:
    st.title("Video Monitoring")
    st.write("Process an uploaded video with ByteTrack IDs and save an annotated MP4.")
    uploaded = st.file_uploader("Choose a video", type=["mp4", "mov", "avi", "mkv"], key="video_upload")
    detector, error = detector_state()
    if error:
        st.warning(error)
    if uploaded is None:
        return
    st.caption(f"Selected file: {uploaded.name} ({uploaded.size / (1024 * 1024):.1f} MB)")
    if detector is None:
        return
    video_digest = hashlib.sha256(uploaded.getvalue()).hexdigest()
    if st.button("Process video", type="primary"):
        session_id = database.start_session("Video")
        progress = st.progress(0.0, text="Preparing video...")
        output_path = default_video_output(uploaded.name)
        input_path = None
        try:
            suffix = Path(uploaded.name).suffix or ".mp4"
            with tempfile.NamedTemporaryFile(
                prefix="ppe_input_", suffix=suffix, delete=False
            ) as temporary:
                temporary.write(uploaded.getvalue())
                input_path = Path(temporary.name)
            tracker = detector.new_tracker()
            result = process_video(
                input_path,
                output_path,
                tracker,
                database,
                session_id,
                progress_callback=lambda value: progress.progress(value, text="Processing video..."),
            )
            st.session_state["video_result"] = {**result, "digest": video_digest}
            progress.progress(1.0, text="Video processing complete.")
        except Exception as exc:
            database.finish_session(session_id)
            progress.empty()
            st.exception(exc)
        finally:
            if input_path and input_path.exists():
                input_path.unlink(missing_ok=True)
    result = st.session_state.get("video_result")
    if result and result.get("digest") == video_digest and Path(result["output_path"]).is_file():
        st.subheader("Processed video")
        st.video(str(result["output_path"]))
        stats = st.columns(4)
        stats[0].metric("Frames processed", result["frames_processed"])
        stats[1].metric("Workers observed", result["workers_detected"])
        stats[2].metric("Potential violations saved", result["violations_saved"])
        stats[3].metric("Video duration", f"{result['duration_seconds']:.1f}s")
        st.download_button(
            "Download processed video",
            data=Path(result["output_path"]).read_bytes(),
            file_name=Path(result["output_path"]).name,
            mime="video/mp4",
        )


def render_live_monitoring(database: Database) -> None:
    st.title("Live Monitoring")
    st.write("Use the browser camera to inspect a live stream. Camera access is handled by WebRTC.")
    detector, error = detector_state()
    if error:
        st.warning(error)
        return
    reset_live = st.button("Start a fresh live session")
    if reset_live or "live_context" not in st.session_state:
        try:
            with st.spinner("Loading an isolated tracking model..."):
                tracker = detector.new_tracker()
            session_id = database.start_session("Webcam")
            st.session_state["live_context"] = {
                "tracker": tracker,
                "session_id": session_id,
                "lock": threading.RLock(),
                "observations": {},
                "frames": 0,
                "workers": set(),
                "ended": False,
            }
        except Exception as exc:
            st.error(f"Could not initialize live monitoring: {exc}")
            return

    context = st.session_state["live_context"]
    if context["ended"]:
        st.info("This session has ended. Start a fresh session to monitor again.")
        return

    def video_frame_callback(frame: av.VideoFrame) -> av.VideoFrame:
        bgr = frame.to_ndarray(format="bgr24")
        with context["lock"]:
            detections = context["tracker"].track(bgr)
            assessments = evaluate_workers(detections, bgr.shape)
            annotated = annotate_frame(bgr, detections, assessments)
            update_observation_map(context["observations"], assessments)
            context["frames"] += 1
            context["last_annotated"] = annotated
            context["last_assessments"] = assessments
            context["workers"].update(
                item.worker_id for item in assessments if item.worker_id is not None
            )
            if context["frames"] % 15 == 0:
                database.save_observations(
                    context["session_id"], context["observations"].values()
                )
                persist_assessments(
                    database, annotated, assessments, "Webcam", context["session_id"]
                )
        return av.VideoFrame.from_ndarray(annotated, format="bgr24")

    def on_video_ended() -> None:
        with context["lock"]:
            database.save_observations(
                context["session_id"], context["observations"].values()
            )
            if context.get("last_annotated") is not None:
                persist_assessments(
                    database, context["last_annotated"], context.get("last_assessments", []),
                    "Webcam", context["session_id"]
                )
            database.finish_session(
                context["session_id"],
                frames_processed=context["frames"],
                workers_detected=len(context["workers"]),
            )
            context["ended"] = True

    try:
        webrtc_streamer(
            key=f"ppe-live-{context['session_id']}",
            video_frame_callback=video_frame_callback,
            on_video_ended=on_video_ended,
            media_stream_constraints={"video": True, "audio": False},
            rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
        )
    except Exception as exc:
        st.error(f"Could not start the webcam stream: {exc}")
    st.caption(
        "Press START in the video panel to begin and STOP to finish. On a remote host, "
        "webcam access needs HTTPS and working WebRTC connectivity."
    )
    st.subheader("Recent webcam alerts")
    alerts = [
        row for row in database.get_violations(limit=100)
        if row["session_id"] == context["session_id"]
    ]
    if alerts:
        st.dataframe(pd.DataFrame(alerts), use_container_width=True, hide_index=True)
    else:
        st.info("No potential violations recorded in this session.")


def render_analytics(database: Database) -> None:
    st.title("Analytics")
    violations = violations_frame(database.get_violations())
    observations = observations_frame(database.get_observations())
    summary = analytics_summary(violations, observations)
    columns = st.columns(3)
    columns[0].metric("Assessable worker observations", summary["assessed_workers"])
    columns[1].metric("Compliant observations", summary["compliant_workers"])
    columns[2].metric("Compliance rate", format_percentage(summary["compliance_rate"]))
    if violations.empty:
        st.info("Analytics will appear after the system records monitoring activity.")
        return
    left, right = st.columns(2)
    by_type = violations["violation_type"].value_counts().rename_axis("Violation type").reset_index(name="Count")
    left.plotly_chart(
        px.bar(by_type, x="Violation type", y="Count", color="Violation type", title="Violations by type"),
        use_container_width=True,
    )
    right.plotly_chart(
        px.pie(
            names=["Potential violations", "Compliant observations"],
            values=[
                len(violations),
                int((observations["status"] == "Compliant").sum()) if not observations.empty else 0,
            ],
            title="Potential violations and compliant observations",
            hole=0.45,
        ),
        use_container_width=True,
    )
    timeline = violations_over_time(violations)
    if not timeline.empty:
        st.plotly_chart(
            px.line(timeline, x="date", y="count", markers=True, title="Violations over time"),
            use_container_width=True,
        )
    st.caption("Only recorded observations and actual model outputs are included in these charts.")


def render_violation_history(database: Database) -> None:
    st.title("Violation History")
    records = database.get_violations()
    if not records:
        st.info("No potential violations have been saved.")
        return
    frame = violations_frame(records)
    st.dataframe(
        frame[
            [
                "id", "worker_id", "violation_type", "status", "confidence",
                "timestamp", "source_type", "evidence_path",
            ]
        ],
        use_container_width=True,
        hide_index=True,
    )
    st.subheader("Evidence")
    for item in records[:20]:
        label = f"#{item['id']} · {item['violation_type']} · {item['timestamp']}"
        with st.expander(label):
            evidence = resolve_project_path(item.get("evidence_path"))
            if evidence and evidence.is_file():
                st.image(str(evidence), use_container_width=True)
            else:
                st.caption("Evidence image is unavailable at its recorded path.")


def render_reports(database: Database) -> None:
    st.title("Reports")
    records = database.get_violations()
    summary = database.summary()
    left, right = st.columns(2)
    left.metric("Potential violations", summary["total_violations"])
    right.metric("Compliance rate", format_percentage(summary["compliance_rate"]))
    csv_path = export_csv(records, ROOT_DIR / "outputs" / "ppe_violations.csv")
    csv_data = csv_path.read_bytes()
    st.download_button(
        "Download violation history as CSV",
        data=csv_data,
        file_name="ppe_violations.csv",
        mime="text/csv",
    )
    try:
        pdf_path = export_pdf(records, summary, ROOT_DIR / "outputs" / "ppe_report.pdf")
        st.download_button(
            "Download safety summary as PDF",
            data=pdf_path.read_bytes(),
            file_name="ppe_report.pdf",
            mime="application/pdf",
        )
    except Exception as exc:
        st.error(f"Could not create the PDF report: {exc}")
    st.caption("The report includes stored events and database summary statistics only.")


def main() -> None:
    database = get_database()
    st.sidebar.title("PPE Safety Monitor")
    page = st.sidebar.radio(
        "Pages",
        [
            "Overview",
            "Image Detection",
            "Video Monitoring",
            "Live Monitoring",
            "Analytics",
            "Violation History",
            "Reports",
        ],
    )
    st.sidebar.caption(f"Database: {DATABASE_PATH}")
    st.sidebar.caption(f"Model weights: {MODEL_PATH}")
    if page == "Overview":
        render_overview(database)
    elif page == "Image Detection":
        render_image_detection(database)
    elif page == "Video Monitoring":
        render_video_monitoring(database)
    elif page == "Live Monitoring":
        render_live_monitoring(database)
    elif page == "Analytics":
        render_analytics(database)
    elif page == "Violation History":
        render_violation_history(database)
    else:
        render_reports(database)


if __name__ == "__main__":
    main()
