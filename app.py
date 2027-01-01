"""Check a URL from the command line, or serve the model over HTTP.

python app.py <url>     check one URL
python app.py           start the API: POST /predict {"url": "..."}
"""
import sys
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, request

from features import FEATURES, extract

MODEL = Path(__file__).with_name("phishing_model.pkl")
app = Flask(__name__)
_model = None


def phishing_score(url):
    """Share of the forest's vote for phishing, from 0 to 1."""
    global _model
    row = pd.DataFrame([extract(url)])[FEATURES]
    if _model is None:
        if not MODEL.exists():
            raise FileNotFoundError("No trained model yet. Run: python train.py")
        _model = joblib.load(MODEL)
    return float(_model.predict_proba(row)[0][1])


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True)
    url = data.get("url") if isinstance(data, dict) else None
    if not isinstance(url, str):
        return jsonify({"error": "Send JSON with a 'url' string."}), 400
    try:
        score = phishing_score(url)
    except ValueError as error:
        return jsonify({"error": str(error)}), 400
    return jsonify({"is_phishing": score >= 0.5, "score": round(score, 3)})


if __name__ == "__main__":
    if len(sys.argv) > 1:
        try:
            result = phishing_score(sys.argv[1])
        except (ValueError, FileNotFoundError) as error:
            sys.exit(str(error))
        print(f"{'PHISHING' if result >= 0.5 else 'LEGITIMATE'} (score {result:.2f})")
    else:
        app.run()
