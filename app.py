"""
Malaria Detection Web App — Flask Backend

Serves the patient intake form, processes image uploads and symptom data,
runs ML inference, and returns risk assessments.
"""

import os
import json
import logging
import uuid
from datetime import datetime

import numpy as np
from PIL import Image
from flask import Flask, render_template, request, jsonify, session
from config import Config
from gradcam import generate_gradcam, cleanup_old_gradcam
from models_db import db, Screening

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------
app = Flask(__name__)
app.config.from_object(Config)

db.init_app(app)
with app.app_context():
    db.create_all()

os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
os.makedirs(app.config["GRADCAM_FOLDER"], exist_ok=True)

# ---------------------------------------------------------------------------
# Translation loading
# ---------------------------------------------------------------------------
SUPPORTED_LANGS = ["en", "fr", "es", "sw"]
_translations = {}

def _load_translations():
    """Load all translation JSON files at startup."""
    trans_dir = os.path.join(os.path.dirname(__file__), "translations")
    for lang in SUPPORTED_LANGS:
        filepath = os.path.join(trans_dir, f"{lang}.json")
        if os.path.exists(filepath):
            with open(filepath, encoding="utf-8") as f:
                _translations[lang] = json.load(f)
    if "en" not in _translations:
        _translations["en"] = {}

_load_translations()


@app.context_processor
def inject_translations():
    """Inject translation dict `t` and current `lang` into all templates."""
    lang = request.args.get("lang") or session.get("lang") or "en"
    if lang not in _translations:
        lang = "en"
    session["lang"] = lang
    return {
        "t": _translations[lang],
        "lang": lang,
        "supported_langs": SUPPORTED_LANGS,
        "translations": _translations,
    }


# Structured logging — no patient PII
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("app.log"),
    ],
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------
model = None
ml_threshold = 0.5


def load_model():
    """Load the trained Keras model and optimal threshold. Called once at startup."""
    global model, ml_threshold
    model_path = app.config["MODEL_PATH"]
    if not os.path.exists(model_path):
        logger.warning("Model file not found at %s. Predictions will be unavailable.", model_path)
        return
    try:
        from tensorflow import keras
        model = keras.models.load_model(model_path)
        logger.info("Model loaded successfully from %s", model_path)
    except Exception as e:
        logger.error("Failed to load model: %s", e)

    # Load optimal threshold if available
    threshold_path = app.config.get("THRESHOLD_PATH", "")
    if os.path.exists(threshold_path):
        try:
            with open(threshold_path) as f:
                ml_threshold = float(f.read().strip())
            logger.info("Optimal threshold loaded: %.4f", ml_threshold)
        except Exception:
            logger.warning("Could not read threshold file, using default 0.5")


# Load model at module level so gunicorn picks it up (not just __main__)
load_model()

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def allowed_file(filename):
    """Check if the uploaded file has an allowed extension."""
    return "." in filename and filename.rsplit(".", 1)[1].lower() in app.config["ALLOWED_EXTENSIONS"]


def preprocess_image(filepath):
    """Load, resize, and prepare an image for EfficientNet inference."""
    img = Image.open(filepath).convert("RGB")
    img = img.resize(app.config["IMAGE_SIZE"])
    # EfficientNet expects [0, 255] range — no rescaling needed
    arr = np.array(img, dtype=np.float32)
    return np.expand_dims(arr, axis=0)


def get_age_multiplier(age):
    """Return age-based risk multiplier based on WHO vulnerability groups."""
    multipliers = app.config["AGE_RISK_MULTIPLIERS"]
    try:
        age = int(age)
    except (ValueError, TypeError):
        return multipliers["adult_15_60"]

    if age < 5:
        return multipliers["child_under_5"]
    elif age < 15:
        return multipliers["child_5_14"]
    elif age <= 60:
        return multipliers["adult_15_60"]
    else:
        return multipliers["elderly_over_60"]


def compute_symptom_score(symptoms):
    """
    Compute a normalized symptom risk score (0–1) with combination bonuses.

    The classic malaria triad (fever + chills + sweating) occurring together
    is highly specific to malaria and receives a bonus score beyond the sum
    of individual weights.

    Args:
        symptoms: list of symptom keys that the patient has checked.

    Returns:
        tuple: (score, has_triad, has_severe)
            - score: float between 0 and 1
            - has_triad: bool, whether the classic triad is present
            - has_severe: bool, whether severe malaria indicators are present
    """
    weights = app.config["SYMPTOM_WEIGHTS"]
    triad_bonus = app.config["TRIAD_BONUS"]
    max_score = app.config["MAX_SYMPTOM_SCORE"] + triad_bonus

    symptom_set = set(symptoms)

    # Base score from individual weights
    raw = sum(weights.get(s, 0) for s in symptoms)

    # Classic malaria triad bonus: fever + chills + sweating together
    has_triad = {"fever", "chills", "sweating"}.issubset(symptom_set)
    if has_triad:
        raw += triad_bonus

    # Severe malaria indicator
    has_severe = "jaundice" in symptom_set

    score = min(raw / max_score, 1.0)
    return score, has_triad, has_severe


def compute_risk(ml_confidence, symptom_score, has_triad, has_severe, age):
    """
    Compute final risk score with intelligent aggregation.

    The aggregation adapts based on:
    - ML confidence level (high confidence = trust the model more)
    - Classic triad presence (if triad + ML negative = flag for retest)
    - Severe indicators (jaundice = immediate escalation)
    - Patient age (children <5 and elderly are more vulnerable)

    Args:
        ml_confidence: float, model's P(Parasitized) output
        symptom_score: float, normalized symptom score (0-1)
        has_triad: bool, classic triad present
        has_severe: bool, jaundice or other severe indicators
        age: str or int, patient age

    Returns:
        tuple: (final_score, risk_level, flags)
    """
    ml_weight = app.config["ML_WEIGHT"]
    symptom_weight = app.config["SYMPTOM_WEIGHT"]
    flags = []

    # Adaptive weighting: when ML is highly confident, trust it more
    if model is not None and ml_confidence > app.config["ML_HIGH_CONFIDENCE"]:
        ml_weight = 0.80
        symptom_weight = 0.20
    elif model is not None and ml_confidence < (1 - app.config["ML_HIGH_CONFIDENCE"]):
        # ML is highly confident it's negative
        ml_weight = 0.75
        symptom_weight = 0.25

    # Base aggregation
    risk_ml = ml_confidence if model is not None else 0.5
    final_score = ml_weight * risk_ml + symptom_weight * symptom_score

    # Triad override: if classic triad present but ML says negative,
    # boost the score — could be early infection not yet visible in smear
    if has_triad and model is not None and ml_confidence < ml_threshold:
        final_score += app.config["TRIAD_OVERRIDE_BOOST"]
        flags.append("flag_triad_negative")

    # Severe malaria escalation: jaundice always pushes toward high risk
    if has_severe:
        final_score = max(final_score, 0.60)
        flags.append("flag_severe_jaundice")

    # Age-based adjustment
    age_multiplier = get_age_multiplier(age)
    if age_multiplier != 1.0:
        final_score *= age_multiplier
        try:
            age_val = int(age)
            if age_val < 5:
                flags.append("flag_child_under_5")
            elif age_val > 60:
                flags.append("flag_elderly")
        except (ValueError, TypeError):
            pass

    # Clamp to [0, 1]
    final_score = min(max(final_score, 0.0), 1.0)

    # Determine risk level
    if final_score < app.config["RISK_LOW_THRESHOLD"]:
        risk_level = "Low"
    elif final_score < app.config["RISK_HIGH_THRESHOLD"]:
        risk_level = "Medium"
    else:
        risk_level = "High"

    return final_score, risk_level, flags


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    """Process patient form, symptom data, and uploaded image."""
    # --- Image validation ---
    if "image" not in request.files:
        return jsonify({"error": "No image file provided."}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "No file selected."}), 400

    if not allowed_file(file.filename):
        return jsonify({"error": "Invalid file type. Only PNG, JPG, JPEG are accepted."}), 400

    # Save temporarily with unique name
    ext = file.filename.rsplit(".", 1)[1].lower()
    temp_filename = f"{uuid.uuid4().hex}.{ext}"
    temp_path = os.path.join(app.config["UPLOAD_FOLDER"], temp_filename)

    try:
        file.save(temp_path)

        # Verify it's a real image
        try:
            img_check = Image.open(temp_path)
            img_check.verify()
        except Exception:
            return jsonify({"error": "Uploaded file is not a valid image."}), 400

        # --- ML Inference ---
        ml_confidence = 0.0
        ml_prediction = "Unavailable"
        gradcam_url = None

        if model is not None:
            processed = preprocess_image(temp_path)
            prediction = model.predict(processed, verbose=0)[0][0]
            ml_confidence = float(prediction)
            ml_prediction = "Parasitized" if ml_confidence >= ml_threshold else "Uninfected"

            # Generate Grad-CAM heatmap
            cleanup_old_gradcam(app.config["GRADCAM_FOLDER"], app.config["GRADCAM_MAX_AGE"])
            gradcam_filename = f"{uuid.uuid4().hex}.png"
            gradcam_path = os.path.join(app.config["GRADCAM_FOLDER"], gradcam_filename)
            if generate_gradcam(model, processed, gradcam_path, temp_path):
                gradcam_url = f"/static/gradcam/{gradcam_filename}"
                logger.info("Grad-CAM generated: %s", gradcam_filename)
        else:
            logger.warning("Model not loaded — returning default prediction.")

        # --- Symptom scoring ---
        symptoms = request.form.getlist("symptoms")
        symptom_score, has_triad, has_severe = compute_symptom_score(symptoms)

        # --- Risk aggregation ---
        patient_age = request.form.get("patient_age", "")
        final_score, risk_level, flags = compute_risk(
            ml_confidence, symptom_score, has_triad, has_severe, patient_age
        )

        # --- Build result ---
        result = {
            "patient_name": request.form.get("patient_name", "Unknown"),
            "patient_age": patient_age,
            "patient_location": request.form.get("patient_location", ""),
            "screening_date": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "ml_prediction": ml_prediction,
            "ml_confidence": round(ml_confidence * 100, 1),
            "symptom_score": round(symptom_score * 100, 1),
            "symptoms_checked": symptoms,
            "has_triad": has_triad,
            "has_severe": has_severe,
            "final_score": round(final_score * 100, 1),
            "risk_level": risk_level,
            "flags": flags,
            "gradcam_url": gradcam_url,
        }

        # Persist to database
        screening = Screening(
            screening_date=result["screening_date"],
            patient_name=result["patient_name"],
            patient_age=result["patient_age"],
            patient_location=result["patient_location"],
            ml_prediction=result["ml_prediction"],
            ml_confidence=result["ml_confidence"],
            symptom_score=result["symptom_score"],
            symptoms_checked=",".join(result["symptoms_checked"]),
            has_triad=result["has_triad"],
            has_severe=result["has_severe"],
            final_score=result["final_score"],
            risk_level=result["risk_level"],
            flags=",".join(result["flags"]),
        )
        db.session.add(screening)
        db.session.commit()

        # Store in session for result page
        session["result"] = result

        # Log prediction (no PII)
        logger.info(
            "Prediction: ml=%s (%.1f%%), symptom=%.1f%%, triad=%s, severe=%s, "
            "final=%.1f%%, risk=%s, flags=%d",
            ml_prediction, ml_confidence * 100,
            symptom_score * 100, has_triad, has_severe,
            final_score * 100, risk_level, len(flags),
        )

        return jsonify({"success": True, "result": result})

    finally:
        # Auto-cleanup: always delete uploaded image
        if os.path.exists(temp_path):
            os.remove(temp_path)


@app.route("/result")
def result():
    result_data = session.get("result")
    if not result_data:
        return render_template("index.html")
    return render_template("result.html", result=result_data)


@app.route("/dashboard")
def dashboard():
    page = request.args.get("page", 1, type=int)
    per_page = 20
    pagination = Screening.query.order_by(Screening.id.desc()).paginate(
        page=page, per_page=per_page, error_out=False
    )
    return render_template(
        "dashboard.html",
        screenings=pagination.items,
        pagination=pagination,
    )


# ---------------------------------------------------------------------------
# Error handlers
# ---------------------------------------------------------------------------
@app.errorhandler(413)
def file_too_large(e):
    return jsonify({"error": "File too large. Maximum size is 10 MB."}), 413


@app.errorhandler(500)
def internal_error(e):
    logger.error("Internal server error: %s", e)
    return jsonify({"error": "An internal error occurred. Please try again."}), 500


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    load_model()
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_ENV") == "development"
    app.run(debug=debug, host="0.0.0.0", port=port)
