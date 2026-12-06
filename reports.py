"""CSV and PDF export helpers."""
import csv
from pathlib import Path
from typing import Iterable

from config import OUTPUT_DIR


CSV_FIELDS = [
    "id", "worker_id", "violation_type", "status", "confidence",
    "timestamp", "source_type", "session_id", "evidence_path",
]


def export_csv(records: Iterable[dict], output_path: str | Path | None = None) -> Path:
    output_path = Path(output_path or OUTPUT_DIR / "ppe_violations.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    return output_path


def export_pdf(
    records: Iterable[dict],
    summary: dict,
    output_path: str | Path | None = None,
) -> Path:
    try:
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import landscape, letter
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.lib.units import inch
        from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    except ImportError as exc:
        raise RuntimeError("Install ReportLab to create PDF reports.") from exc

    output_path = Path(output_path or OUTPUT_DIR / "ppe_report.pdf")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(records)
    document = SimpleDocTemplate(
        str(output_path),
        pagesize=landscape(letter),
        rightMargin=0.45 * inch,
        leftMargin=0.45 * inch,
        topMargin=0.45 * inch,
        bottomMargin=0.45 * inch,
    )
    styles = getSampleStyleSheet()
    story = [
        Paragraph("PPE Safety Monitoring Report", styles["Title"]),
        Spacer(1, 0.18 * inch),
        Paragraph(
            f"Monitoring sessions: {summary.get('total_sessions', 0)} | "
            f"Workers observed: {summary.get('total_workers', 0)} | "
            f"Potential violations: {summary.get('total_violations', 0)}",
            styles["BodyText"],
        ),
    ]
    rate = summary.get("compliance_rate")
    story.append(
        Paragraph(
            "Compliance rate: not available" if rate is None else f"Compliance rate: {rate:.1f}%",
            styles["BodyText"],
        )
    )
    story.append(Spacer(1, 0.18 * inch))
    table_data = [["ID", "Worker ID", "Violation", "Confidence", "Date and time", "Source"]]
    for item in rows[:250]:
        table_data.append(
            [
                str(item.get("id", "")),
                str(item.get("worker_id") if item.get("worker_id") is not None else "N/A"),
                str(item.get("violation_type", "")),
                f"{float(item.get('confidence') or 0):.2f}",
                str(item.get("timestamp", "")),
                str(item.get("source_type", "")),
            ]
        )
    if len(table_data) == 1:
        table_data.append(["", "", "No violation records", "", "", ""])
    table = Table(
        table_data,
        repeatRows=1,
        colWidths=[0.45 * inch, 0.7 * inch, 2.0 * inch, 0.8 * inch, 2.7 * inch, 1.0 * inch],
    )
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#24445D")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#D9D9D9")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F3F6F8")]),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(table)
    document.build(story)
    return output_path
