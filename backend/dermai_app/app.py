

import os
import io
import uuid
import sqlite3
from functools import wraps

import numpy as np
import onnxruntime as ort
from PIL import Image, UnidentifiedImageError
from flask import Flask, request, jsonify, session, send_file, send_from_directory
from werkzeug.security import generate_password_hash, check_password_hash

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "DermAI_EfficientNetB0_FineTuned.onnx")
DB_PATH = os.path.join(BASE_DIR, "dermai.db")
UPLOAD_DIR = os.path.join(BASE_DIR, "private_uploads")

os.makedirs(UPLOAD_DIR, exist_ok=True)

app = Flask(__name__)
app.secret_key = os.environ.get("DERMAI_SECRET_KEY", "local-demo-secret-change-before-deployment")
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"

CLASS_NAMES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]

CLASS_DESCRIPTIONS = {
    "akiec": "Actinic keratoses and intraepithelial carcinoma",
    "bcc": "Basal cell carcinoma",
    "bkl": "Benign keratosis-like lesions",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Melanocytic nevi",
    "vasc": "Vascular lesions"
}

print("Loading DermAI ONNX model...")
model_session = ort.InferenceSession(
    MODEL_PATH,
    providers=["CPUExecutionProvider"]
)
input_name = model_session.get_inputs()[0].name
print("DermAI model loaded successfully.")


def get_db():
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_database():
    with get_db() as db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL CHECK(role IN ('patient', 'doctor')),
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)

        db.execute("""
            CREATE TABLE IF NOT EXISTS reports (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                patient_id INTEGER NOT NULL,
                image_path TEXT NOT NULL,
                prediction_label TEXT NOT NULL,
                confidence REAL NOT NULL,
                model_status TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'Pending',
                medicines TEXT DEFAULT '',
                instructions TEXT DEFAULT '',
                notes TEXT DEFAULT '',
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY(patient_id) REFERENCES users(id)
            )
        """)


initialize_database()

def user_data(user):
    return {
        "id": user["id"],
        "name": user["name"],
        "email": user["email"],
        "role": user["role"]
    }


def login_required(function):
    @wraps(function)
    def wrapper(*args, **kwargs):
        if not session.get("user_id"):
            return jsonify({"error": "Please log in first."}), 401
        return function(*args, **kwargs)
    return wrapper


def role_required(role):
    def decorator(function):
        @wraps(function)
        @login_required
        def wrapper(*args, **kwargs):
            if session.get("role") != role:
                return jsonify({"error": "You are not authorized."}), 403
            return function(*args, **kwargs)
        return wrapper
    return decorator


def get_report(report_id):
    with get_db() as db:
        return db.execute("""
            SELECT reports.*, users.name AS patient_name,
                   users.email AS patient_email
            FROM reports
            JOIN users ON users.id = reports.patient_id
            WHERE reports.id = ?
        """, (report_id,)).fetchone()


def report_data(report):
    return {
        "id": report["id"],
        "patient_name": report["patient_name"],
        "patient_email": report["patient_email"],
        "prediction_label": report["prediction_label"],
        "confidence": report["confidence"],
        "model_status": report["model_status"],
        "status": report["status"],
        "created_at": report["created_at"],
        "medicines": report["medicines"] or "",
        "instructions": report["instructions"] or "",
        "notes": report["notes"] or ""
    }


@app.route("/", methods=["GET"])
def home():
    return send_from_directory(BASE_DIR, "index.html")


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "status": "success",
        "message": "DermAI backend is running",
        "model": "EfficientNetB0 ONNX"
    })


@app.route("/api/register", methods=["POST"])
def register():
    data = request.get_json(silent=True) or {}
    name = str(data.get("name", "")).strip()
    email = str(data.get("email", "")).strip().lower()
    password = str(data.get("password", ""))
    role = str(data.get("role", "")).strip().lower()

    if not name or not email or not password or role not in ("patient", "doctor"):
        return jsonify({"error": "Please provide all required details."}), 400

    if len(password) < 8:
        return jsonify({"error": "Password must contain at least 8 characters."}), 400

    try:
        with get_db() as db:
            cursor = db.execute(
                "INSERT INTO users (name, email, password_hash, role) VALUES (?, ?, ?, ?)",
                (name, email, generate_password_hash(password), role)
            )
            user = db.execute(
                "SELECT * FROM users WHERE id = ?", (cursor.lastrowid,)
            ).fetchone()

        session.clear()
        session["user_id"] = user["id"]
        session["role"] = user["role"]
        return jsonify({"user": user_data(user)}), 201

    except sqlite3.IntegrityError:
        return jsonify({"error": "An account with this email already exists."}), 409


@app.route("/api/login", methods=["POST"])
def login():
    data = request.get_json(silent=True) or {}
    email = str(data.get("email", "")).strip().lower()
    password = str(data.get("password", ""))

    with get_db() as db:
        user = db.execute(
            "SELECT * FROM users WHERE email = ?", (email,)
        ).fetchone()

    if not user or not check_password_hash(user["password_hash"], password):
        return jsonify({"error": "Incorrect email or password."}), 401

    session.clear()
    session["user_id"] = user["id"]
    session["role"] = user["role"]
    return jsonify({"user": user_data(user)})


@app.route("/api/me", methods=["GET"])
def me():
    user_id = session.get("user_id")
    if not user_id:
        return jsonify({"user": None})

    with get_db() as db:
        user = db.execute(
            "SELECT * FROM users WHERE id = ?", (user_id,)
        ).fetchone()

    if not user:
        session.clear()
        return jsonify({"user": None})

    return jsonify({"user": user_data(user)})


@app.route("/api/logout", methods=["POST"])
def logout():
    session.clear()
    return jsonify({"message": "Logged out successfully."})

@app.route("/api/reports", methods=["GET"])
@login_required
def list_reports():
    with get_db() as db:
        if session["role"] == "doctor":
            rows = db.execute("""
                SELECT reports.*, users.name AS patient_name,
                       users.email AS patient_email
                FROM reports
                JOIN users ON users.id = reports.patient_id
                ORDER BY reports.id DESC
            """).fetchall()
        else:
            rows = db.execute("""
                SELECT reports.*, users.name AS patient_name,
                       users.email AS patient_email
                FROM reports
                JOIN users ON users.id = reports.patient_id
                WHERE reports.patient_id = ?
                ORDER BY reports.id DESC
            """, (session["user_id"],)).fetchall()

    return jsonify({"reports": [report_data(row) for row in rows]})


@app.route("/api/reports", methods=["POST"])
@role_required("patient")
def create_report():
    if "image" not in request.files:
        return jsonify({"error": "Please select an image."}), 400

    uploaded_file = request.files["image"]

    if not uploaded_file.filename:
        return jsonify({"error": "No image selected."}), 400

    try:
        raw_image = uploaded_file.read()
        if not raw_image:
            return jsonify({"error": "The selected file is empty."}), 400

        image = Image.open(io.BytesIO(raw_image))
        image.verify()
        image = Image.open(io.BytesIO(raw_image)).convert("RGB")
        image = image.resize((224, 224))

        stored_name = str(uuid.uuid4()) + ".jpg"
        stored_path = os.path.join(UPLOAD_DIR, stored_name)
        image.save(stored_path, format="JPEG", quality=95)

        image_array = np.asarray(image, dtype=np.float32)
        image_array = np.expand_dims(image_array, axis=0)

        predictions = model_session.run(
            None, {input_name: image_array}
        )[0][0]

        predicted_index = int(np.argmax(predictions))
        predicted_class = CLASS_NAMES[predicted_index]
        confidence = float(predictions[predicted_index])

        with get_db() as db:
            cursor = db.execute("""
                INSERT INTO reports (
                    patient_id, image_path, prediction_label,
                    confidence, model_status, status
                ) VALUES (?, ?, ?, ?, ?, ?)
            """, (
                session["user_id"],
                stored_path,
                predicted_class,
                confidence,
                "Experimental AI model",
                "Pending"
            ))
            report_id = cursor.lastrowid

        report = get_report(report_id)
        return jsonify({"report": report_data(report)}), 201

    except (UnidentifiedImageError, OSError, ValueError):
        return jsonify({"error": "Please upload a valid image file."}), 400
    except Exception:
        app.logger.exception("Image prediction failed")
        return jsonify({"error": "Unable to process this image."}), 500


@app.route("/api/reports/<int:report_id>/image", methods=["GET"])
@login_required
def report_image(report_id):
    report = get_report(report_id)

    if not report:
        return jsonify({"error": "Report not found."}), 404

    if session["role"] == "patient" and report["patient_id"] != session["user_id"]:
        return jsonify({"error": "You are not allowed to view this image."}), 403

    if not os.path.isfile(report["image_path"]):
        return jsonify({"error": "Image file not found."}), 404

    return send_file(report["image_path"], mimetype="image/jpeg")


@app.route("/api/reports/<int:report_id>/view", methods=["POST"])
@role_required("doctor")
def mark_report_viewed(report_id):
    report = get_report(report_id)

    if not report:
        return jsonify({"error": "Report not found."}), 404

    with get_db() as db:
        db.execute(
            "UPDATE reports SET status = 'Reviewed' WHERE id = ?",
            (report_id,)
        )

    return jsonify({"message": "Report marked as reviewed."})


@app.route("/api/reports/<int:report_id>/prescription", methods=["POST"])
@role_required("doctor")
def save_prescription(report_id):
    report = get_report(report_id)

    if not report:
        return jsonify({"error": "Report not found."}), 404

    data = request.get_json(silent=True) or {}
    medicines = str(data.get("medicines", "")).strip()
    instructions = str(data.get("instructions", "")).strip()
    notes = str(data.get("notes", "")).strip()

    with get_db() as db:
        db.execute("""
            UPDATE reports
            SET medicines = ?, instructions = ?, notes = ?, status = 'Reviewed'
            WHERE id = ?
        """, (medicines, instructions, notes, report_id))

    return jsonify({"message": "Prescription saved successfully."})


@app.errorhandler(413)
def file_too_large(error):
    return jsonify({"error": "Image must be smaller than 5 MB."}), 413


if __name__ == "__main__":
    print("Starting DermAI application...")
    print("Database:", DB_PATH)
    print("Upload folder:", UPLOAD_DIR)
    print("Open http://127.0.0.1:5000 in your browser")
    app.run(host="127.0.0.1", port=5000, debug=False)
