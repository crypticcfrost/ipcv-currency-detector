"""
Flask API for IPCV currency demo — serves static UI and /api/detect.
"""

from __future__ import annotations

import base64

import cv2
import numpy as np
from flask import Flask, jsonify, request, send_from_directory

from detector import analyze_frame, overlay_to_jpeg_bytes

app = Flask(__name__, static_folder="static", static_url_path="/static")


@app.get("/api/health")
def health():
    return jsonify({"ok": True})


@app.get("/")
def root():
    return send_from_directory("static", "index.html")


@app.post("/api/detect")
def api_detect():
    payload = request.get_json(silent=True) or {}
    b64 = payload.get("image")
    if not b64 or not isinstance(b64, str):
        return jsonify({"ok": False, "error": "missing_base64_image"}), 400
    try:
        raw = base64.b64decode(b64.split(",")[-1])
    except Exception:
        return jsonify({"ok": False, "error": "invalid_base64"}), 400

    arr = np.frombuffer(raw, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        return jsonify({"ok": False, "error": "decode_failed"}), 400

    currency = payload.get("currency", "INR")
    if not isinstance(currency, str):
        currency = "INR"
    currency = currency.strip().upper()
    if currency not in ("INR", "EUR"):
        currency = "INR"

    result = analyze_frame(bgr, currency=currency)
    preview_b64 = None
    if result.overlay_bgr is not None:
        jpg = overlay_to_jpeg_bytes(result.overlay_bgr)
        preview_b64 = "data:image/jpeg;base64," + base64.b64encode(jpg).decode("ascii")

    return jsonify(
        {
            "ok": True,
            "currency": currency,
            "denomination": result.denomination,
            "confidence": round(result.confidence, 4),
            "legitimacy_score": round(result.legitimacy_score, 2),
            "metrics": result.metrics,
            "preview": preview_b64,
            "freeze_subtitle": result.freeze_subtitle,
        }
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5050, debug=False, threaded=True)
