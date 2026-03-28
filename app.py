"""
The Empathy Engine – Flask Web API + UI
========================================
Endpoints
---------
GET  /                   → Web UI (templates/index.html)
POST /api/synthesize     → JSON body {text, backend} → streams WAV + JSON metadata
GET  /api/audio/<fname>  → Serve generated audio file
GET  /api/profiles       → Emotion→voice profile table
GET  /api/health         → Health check
"""

import json
import logging
import os
import uuid

from flask import (
    Flask,
    jsonify,
    render_template,
    request,
    send_from_directory,
    abort,
)

from empathy_engine import EmotionDetector, VoiceModulator, TTSEngine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s – %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("empathy_engine.app")

app = Flask(__name__, template_folder="templates", static_folder="static")

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

_detector  = EmotionDetector()
_modulator = VoiceModulator()


# ──────────────────────────────────────────────────────────────────────────────
# Helper
# ──────────────────────────────────────────────────────────────────────────────

def _get_engine(backend: str) -> TTSEngine:
    return TTSEngine(backend=backend, output_dir=OUTPUT_DIR)


# ──────────────────────────────────────────────────────────────────────────────
# Routes
# ──────────────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/health")
def health():
    return jsonify({"status": "ok", "service": "The Empathy Engine", "version": "1.0.0"})


@app.route("/api/profiles")
def profiles():
    return jsonify(VoiceModulator.profiles())


@app.route("/api/synthesize", methods=["POST"])
def synthesize():
    data = request.get_json(silent=True) or {}

    text    = (data.get("text") or "").strip()
    backend = data.get("backend", "pyttsx3").lower()

    # ── Validation ────────────────────────────────────────────────────
    if not text:
        return jsonify({"error": "Field 'text' is required and must not be empty."}), 400

    if backend not in ("pyttsx3", "gtts"):
        return jsonify({"error": "Field 'backend' must be 'pyttsx3' or 'gtts'."}), 400

    if len(text) > 2000:
        return jsonify({"error": "Text must be 2000 characters or fewer."}), 400

    # ── Pipeline ──────────────────────────────────────────────────────
    try:
        # 1. Detect emotion
        emotion_result = _detector.detect(text)
        logger.info("Detected emotion: %s (intensity=%.3f)",
                    emotion_result["emotion"], emotion_result["intensity"])

        # 2. Modulate voice parameters
        voice_params = _modulator.get_params(emotion_result)
        logger.info("Voice params: rate=%d, volume=%.2f, pitch=%.3f",
                    voice_params.rate, voice_params.volume, voice_params.pitch_factor)

        # 3. Synthesize speech
        filename   = f"empathy_{uuid.uuid4().hex[:10]}.wav"
        engine     = _get_engine(backend)
        audio_path = engine.synthesize(text, voice_params, filename=filename)

    except RuntimeError as exc:
        logger.error("Synthesis error: %s", exc)
        return jsonify({"error": str(exc)}), 500
    except Exception as exc:
        logger.exception("Unexpected error during synthesis")
        return jsonify({"error": "Internal server error. Check server logs."}), 500

    # ── Response ──────────────────────────────────────────────────────
    audio_filename = os.path.basename(audio_path)
    audio_url      = f"/api/audio/{audio_filename}"

    return jsonify({
        "success":     True,
        "text":        text,
        "backend":     backend,
        "audio_url":   audio_url,
        "filename":    audio_filename,
        "emotion":     emotion_result,
        "voice_params": voice_params.to_dict(),
    })


@app.route("/api/detect", methods=["POST"])
def detect_only():
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({
            "emotion": "neutral", "label": "Neutral / Calm",
            "compound": 0.0, "intensity": 0.0,
            "scores": {"positive": 0, "negative": 0, "neutral": 1, "compound": 0},
        })
    return jsonify(_detector.detect(text))


@app.route("/api/audio/<filename>")
def serve_audio(filename: str):
    safe_name = os.path.basename(filename)
    filepath  = os.path.join(OUTPUT_DIR, safe_name)

    if not os.path.isfile(filepath):
        abort(404)

    return send_from_directory(OUTPUT_DIR, safe_name, mimetype="audio/wav")


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("\n  🎙️  The Empathy Engine – Web Interface")
    print("  ──────────────────────────────────────")
    print("  Running at  →  http://127.0.0.1:5000")
    print("  API docs    →  http://127.0.0.1:5000/api/health\n")
    app.run(debug=True, host="0.0.0.0", port=5000)
