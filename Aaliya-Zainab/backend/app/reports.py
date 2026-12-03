
import csv
import json
import sys
from io import BytesIO, StringIO
from pathlib import Path
from xml.sax.saxutils import escape

import cv2

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import Response

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import (
    getSampleStyleSheet,
    ParagraphStyle,
)
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image as ReportImage,
    PageBreak,
    KeepTogether,
)

from sqlalchemy.orm import Session

from . import models
from .database import get_db
from .security import get_current_user
from .cases import get_own_case


# --------------------------------------------------
# PROJECT PATHS AND ROUTER
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(
    0,
    str(ROOT / "ml" / "inference")
)

router = APIRouter(
    prefix="/reports",
    tags=["reports"]
)

DISCLAIMER = (
    "This is an AI-assisted preliminary screening report. "
    "It is not a standalone medical diagnosis. "
    "Consult a qualified healthcare professional "
    "for clinical evaluation."
)

BLUE = colors.HexColor("#174A6E")
LIGHT_BLUE = colors.HexColor("#EAF2F8")
DARK = colors.HexColor("#243746")
GREY = colors.HexColor("#64748B")


# --------------------------------------------------
# COMMON HELPERS
# --------------------------------------------------

def safe_text(value):
    if value is None or value == "":
        return "Not available"

    return escape(str(value))



def format_json(value):
    if value is None:
        return "Not available"

    if isinstance(value, (dict, list)):
        return json.dumps(
            value,
            indent=2,
            ensure_ascii=False
        )

    return str(value)
def make_wrapped_cell(value, style):
    text = format_json(value)
    text = safe_text(text).replace("\n", "<br/>")
    return Paragraph(text, style)


def resolve_image_path(image):
    """Resolve stored image paths from project upload folders."""

    if not image:
        return None

    stored_path = Path(image.path)

    if stored_path.is_absolute():
        return stored_path if stored_path.is_file() else None

    candidates = [
        ROOT / stored_path,
        ROOT / "uploads" / stored_path.name,
        ROOT / "backend" / "uploads" / stored_path.name,
    ]

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    return None


def make_report_image(image_array, width=75 * mm, height=65 * mm):
    """Convert an OpenCV image into a ReportLab image."""

    if image_array is None:
        return None

    ok, encoded = cv2.imencode(
        ".jpg",
        image_array
    )

    if not ok:
        return None

    image_buffer = BytesIO(encoded.tobytes())

    return ReportImage(
        image_buffer,
        width=width,
        height=height,
        kind="proportional"
    )


def create_image_gallery_cell(title, image_array):
    """Create a consistently sized image and caption cell."""

    if image_array is None:
        return None

    report_image = make_report_image(image_array)

    if report_image is None:
        return None

    cell = [
        Paragraph(
            f"<b>{safe_text(title)}</b>",
            getSampleStyleSheet()["BodyText"]
        ),
        Spacer(1, 5),
        report_image,
    ]

    return cell


def generate_visualizations(image_path):
    """
    Generate report images using the existing DermAI
    preprocessing, lesion detection and Grad-CAM functions.
    """

    original = cv2.imread(str(image_path))

    if original is None:
        return []

    visualizations = []

    # 1. Original image
    visualizations.append(
        ("Original Uploaded Image", original)
    )

    # 2. Preprocessed image
    processed = cv2.resize(
        original,
        (224, 224)
    )

    visualizations.append(
        ("Preprocessed Image (224 x 224)", processed)
    )

    # 3. Lesion detection overlay and 4. Mask
    try:
        from lesion import detect_lesion, overlay

        lesion_result = detect_lesion(original)

        if lesion_result.get("found"):
            overlay_image = overlay(
                original,
                lesion_result
            )

            visualizations.append(
                ("Lesion Detection Overlay", overlay_image)
            )

        mask = lesion_result.get("mask")

        if mask is not None:
            visualizations.append(
                ("Lesion Segmentation Mask", mask)
            )

    except Exception:
        # Other report sections remain available
        pass

    # 5. Grad-CAM
    try:
        from explain import gradcam_overlay

        gradcam_result = gradcam_overlay(original)

        if gradcam_result is not None:
            gradcam_image = gradcam_result[0]

            if gradcam_image is not None:
                visualizations.append(
                    ("Grad-CAM Visualization", gradcam_image)
                )

    except Exception:
        pass

    return visualizations


def draw_page_footer(canvas, doc):
    """Add page numbers and footer to every PDF page."""

    canvas.saveState()

    page_width, _ = A4

    canvas.setStrokeColor(
        colors.HexColor("#D5DEE7")
    )

    canvas.line(
        20 * mm,
        14 * mm,
        page_width - 20 * mm,
        14 * mm
    )

    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(GREY)

    canvas.drawString(
        20 * mm,
        9 * mm,
        "DermAI | AI-assisted preliminary screening"
    )

    canvas.drawRightString(
        page_width - 20 * mm,
        9 * mm,
        f"Page {doc.page}"
    )

    canvas.restoreState()


# --------------------------------------------------
# PDF REPORT
# --------------------------------------------------

@router.get("/analyses/{analysis_id}/pdf")
def download_analysis_report(
    analysis_id: int,
    db: Session = Depends(get_db),
    user: models.User = Depends(get_current_user),
):

    analysis = (
        db.query(models.Analysis)
        .filter(models.Analysis.id == analysis_id)
        .first()
    )

    if not analysis:
        raise HTTPException(
            status_code=404,
            detail="Analysis not found"
        )

    # Patient ownership verification
    case = get_own_case(
        analysis.case_id,
        db,
        user
    )

    patient = (
        db.query(models.Patient)
        .filter(models.Patient.id == case.patient_id)
        .first()
    )

    image = (
        db.query(models.Image)
        .filter(models.Image.id == analysis.image_id)
        .first()
    )

    if not patient:
        raise HTTPException(
            status_code=404,
            detail="Patient record not found"
        )

    # --------------------------------------------------
    # PDF DOCUMENT SETTINGS
    # --------------------------------------------------

    buffer = BytesIO()

    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=20 * mm,
        leftMargin=20 * mm,
        topMargin=18 * mm,
        bottomMargin=20 * mm,
        title="DermAI Analysis Report",
        author="DermAI"
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "DermAITitle",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=23,
        leading=28,
        alignment=TA_CENTER,
        textColor=BLUE,
        spaceAfter=5
    )

    subtitle_style = ParagraphStyle(
        "DermAISubtitle",
        parent=styles["Normal"],
        fontSize=9,
        alignment=TA_CENTER,
        textColor=GREY,
        spaceAfter=14
    )

    section_style = ParagraphStyle(
        "DermAISection",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=13,
        textColor=BLUE,
        spaceBefore=12,
        spaceAfter=8
    )

    small_style = ParagraphStyle(
        "DermAISmall",
        parent=styles["Normal"],
        fontSize=8,
        leading=11,
        textColor=DARK
    )
    risk_style = ParagraphStyle(
        "RiskStyle",
        parent=small_style,
        fontSize=8,
        leading=11,
        wordWrap="CJK",
    )

    story = []

    # --------------------------------------------------
    # HEADER
    # --------------------------------------------------

    story.append(
        Paragraph(
            "DermAI",
            title_style
        )
    )

    story.append(
        Paragraph(
            "SKIN IMAGE ANALYSIS REPORT",
            subtitle_style
        )
    )

    header_data = [
        [
            Paragraph(
                f"<b>Report ID:</b> {analysis.id}",
                small_style
            ),
            Paragraph(
                f"<b>Case ID:</b> {case.id}",
                small_style
            )
        ]
    ]

    header_table = Table(
        header_data,
        colWidths=[80 * mm, 80 * mm]
    )

    header_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), LIGHT_BLUE),
            ("BOX", (0, 0), (-1, -1), 0.5, BLUE),
            ("PADDING", (0, 0), (-1, -1), 9),
        ])
    )

    story.append(header_table)
    story.append(Spacer(1, 12))

    story.append(
        Paragraph(
            safe_text(DISCLAIMER),
            styles["Italic"]
        )
    )

    # --------------------------------------------------
    # PATIENT DETAILS
    # --------------------------------------------------

    story.append(
        Paragraph(
            "1. Patient and Case Information",
            section_style
        )
    )

    patient_data = [
        ["Field", "Details"],
        ["Patient Code", safe_text(patient.patient_code)],
        ["Age", safe_text(patient.age)],
        ["Gender", safe_text(patient.gender)],
        ["Case ID", safe_text(case.id)],
        ["Body Location", safe_text(case.body_location)],
        [
            "Image Filename",
            safe_text(image.filename if image else None)
        ],
        [
            "Image Quality",
            safe_text(image.quality_label if image else None)
        ],
    ]

    patient_table = Table(
        patient_data,
        colWidths=[55 * mm, 105 * mm],
        repeatRows=1
    )

    patient_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), BLUE),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("BACKGROUND", (0, 1), (0, -1), LIGHT_BLUE),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
            ("PADDING", (0, 0), (-1, -1), 7),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ])
    )

    story.append(patient_table)

    # --------------------------------------------------
    # ANALYSIS RESULTS
    # --------------------------------------------------

    story.append(
        Paragraph(
            "2. AI Analysis Results",
            section_style
        )
    )

    confidence = (
        f"{analysis.confidence * 100:.2f}%"
        if analysis.confidence is not None
        else "Not available"
    )

    analysis_data = [
        ["Field", "Result"],
        ["Analysis ID", safe_text(analysis.id)],
        ["Analysis Date", safe_text(analysis.created_at)],
        ["Predicted Condition", safe_text(analysis.predicted_class)],
        ["Confidence", safe_text(confidence)],
        ["Risk Category", safe_text(analysis.risk_category)],
        ["Risk Reasons",make_wrapped_cell(analysis.risk_reasons, risk_style)],
        ["Top Predictions", safe_text(format_json(analysis.top_n))],
        ["Model Version", safe_text(analysis.model_version)],
        ["Review Status", safe_text(analysis.review_status)],
        ["Clinician Notes", safe_text(analysis.clinician_notes)],
    ]

    analysis_table = Table(
        analysis_data,
        colWidths=[55 * mm, 105 * mm],
        repeatRows=1
    )

    analysis_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), BLUE),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("BACKGROUND", (0, 1), (0, -1), LIGHT_BLUE),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
            ("PADDING", (0, 0), (-1, -1), 7),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ])
    )

    story.append(analysis_table)

    # --------------------------------------------------
    # IMAGE GALLERY
    # --------------------------------------------------

    story.append(PageBreak())

    story.append(
        Paragraph(
            "3. Image Analysis and Visualizations",
            section_style
        )
    )

    image_path = resolve_image_path(image)

    if image_path is None:
        story.append(
            Paragraph(
                "The original uploaded image could not be located.",
                styles["BodyText"]
            )
        )
    else:
        visualizations = generate_visualizations(
            image_path
        )

        gallery_cells = []

        for title, image_array in visualizations:
            cell = create_image_gallery_cell(
                title,
                image_array
            )

            if cell:
                gallery_cells.append(cell)

        if not gallery_cells:
            story.append(
                Paragraph(
                    "No image visualizations could be generated.",
                    styles["BodyText"]
                )
            )
        else:
            # Arrange images in two aligned columns
            gallery_rows = []

            for index in range(0, len(gallery_cells), 2):
                left = gallery_cells[index]

                right = (
                    gallery_cells[index + 1]
                    if index + 1 < len(gallery_cells)
                    else ""
                )

                gallery_rows.append([
                    left,
                    right
                ])

            gallery_table = Table(
                gallery_rows,
                colWidths=[82 * mm, 82 * mm],
                hAlign="CENTER"
            )

            gallery_table.setStyle(
                TableStyle([
                    ("BACKGROUND", (0, 0), (-1, -1), colors.white),
                    ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                    ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 8),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                    ("TOPPADDING", (0, 0), (-1, -1), 10),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
                ])
            )

            story.append(gallery_table)

    # --------------------------------------------------
    # IMPORTANT NOTICE
    # --------------------------------------------------

    story.append(Spacer(1, 18))

    story.append(
        Paragraph(
            "4. Important Medical Notice",
            section_style
        )
    )

    story.append(
        Paragraph(
            safe_text(DISCLAIMER),
            styles["BodyText"]
        )
    )

    # --------------------------------------------------
    # BUILD PDF
    # --------------------------------------------------

    doc.build(
        story,
        onFirstPage=draw_page_footer,
        onLaterPages=draw_page_footer
    )

    filename = f"dermai_analysis_{analysis.id}.pdf"

    return Response(
        content=buffer.getvalue(),
        media_type="application/pdf",
        headers={
            "Content-Disposition":
                f'attachment; filename="{filename}"'
        }
    )


# --------------------------------------------------
# CSV REPORT
# --------------------------------------------------

@router.get("/analyses/{analysis_id}/csv")
def download_analysis_csv(
    analysis_id: int,
    db: Session = Depends(get_db),
    user: models.User = Depends(get_current_user),
):

    analysis = (
        db.query(models.Analysis)
        .filter(models.Analysis.id == analysis_id)
        .first()
    )

    if not analysis:
        raise HTTPException(404, "Analysis not found")

    case = get_own_case(
        analysis.case_id,
        db,
        user
    )

    patient = (
        db.query(models.Patient)
        .filter(models.Patient.id == case.patient_id)
        .first()
    )

    image = (
        db.query(models.Image)
        .filter(models.Image.id == analysis.image_id)
        .first()
    )

    if not patient:
        raise HTTPException(404, "Patient record not found")

    output = StringIO()
    writer = csv.writer(output)

    writer.writerow(["Field", "Value"])
    writer.writerow(["Analysis ID", analysis.id])
    writer.writerow(["Case ID", case.id])
    writer.writerow(["Patient Code", patient.patient_code])
    writer.writerow(["Age", patient.age])
    writer.writerow(["Gender", patient.gender])
    writer.writerow(["Body Location", case.body_location])
    writer.writerow(["Image Filename", image.filename if image else "Not available"])
    writer.writerow(["Image Quality", image.quality_label if image else "Not available"])
    writer.writerow(["Analysis Date", analysis.created_at])
    writer.writerow(["Predicted Condition", analysis.predicted_class])
    writer.writerow(["Confidence", analysis.confidence])
    writer.writerow(["Risk Category", analysis.risk_category])
    writer.writerow(["Risk Reasons", format_json(analysis.risk_reasons)])
    writer.writerow(["Top Predictions", format_json(analysis.top_n)])
    writer.writerow(["Model Version", analysis.model_version])
    writer.writerow(["Review Status", analysis.review_status])
    writer.writerow(["Clinician Notes", analysis.clinician_notes])
    writer.writerow(["Disclaimer", DISCLAIMER])

    filename = f"dermai_analysis_{analysis.id}.csv"

    return Response(
        content=output.getvalue(),
        media_type="text/csv",
        headers={
            "Content-Disposition":
                f'attachment; filename="{filename}"'
        }
    )


# --------------------------------------------------
# JSON REPORT
# --------------------------------------------------

@router.get("/analyses/{analysis_id}/json")
def download_analysis_json(
    analysis_id: int,
    db: Session = Depends(get_db),
    user: models.User = Depends(get_current_user),
):

    analysis = (
        db.query(models.Analysis)
        .filter(models.Analysis.id == analysis_id)
        .first()
    )

    if not analysis:
        raise HTTPException(404, "Analysis not found")

    case = get_own_case(
        analysis.case_id,
        db,
        user
    )

    patient = (
        db.query(models.Patient)
        .filter(models.Patient.id == case.patient_id)
        .first()
    )

    image = (
        db.query(models.Image)
        .filter(models.Image.id == analysis.image_id)
        .first()
    )

    if not patient:
        raise HTTPException(404, "Patient record not found")

    report = {
        "analysis_id": analysis.id,
        "case_id": case.id,

        "patient": {
            "patient_code": patient.patient_code,
            "age": patient.age,
            "gender": patient.gender,
        },

        "image": {
            "filename": image.filename if image else None,
            "quality": image.quality_label if image else None,
        },

        "analysis": {
            "date": (
                analysis.created_at.isoformat()
                if analysis.created_at
                else None
            ),
            "predicted_condition": analysis.predicted_class,
            "confidence": analysis.confidence,
            "risk_category": analysis.risk_category,
            "risk_reasons": analysis.risk_reasons,
            "top_predictions": analysis.top_n,
            "model_version": analysis.model_version,
            "review_status": analysis.review_status,
            "clinician_notes": analysis.clinician_notes,
        },

        "disclaimer": DISCLAIMER,
    }

    filename = f"dermai_analysis_{analysis.id}.json"

    return Response(
        content=json.dumps(
            report,
            indent=4,
            ensure_ascii=False
        ),
        media_type="application/json",
        headers={
            "Content-Disposition":
                f'attachment; filename="{filename}"'
        }
    )
