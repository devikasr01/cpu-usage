# score.py
import os
import joblib
import pandas as pd
from flask import Flask, request, jsonify

app = Flask(__name__)
MODEL_PATH = os.environ.get("MODEL_PATH", "models/model.joblib")
model = joblib.load(MODEL_PATH)
FEATURE_ORDER = ["cpu_request","mem_request","cpu_limit","mem_limit","runtime_minutes","controller_kind"]

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status":"ok"})

@app.route("/predict", methods=["POST"])
def predict():
    payload = request.get_json(force=True)
    instances = payload.get("instances", payload)
    if isinstance(instances, dict):
        instances = [instances]
    rows = [[inst.get(k) for k in FEATURE_ORDER] for inst in instances]
    df = pd.DataFrame(rows, columns=FEATURE_ORDER)
    preds = model.predict(df).tolist()
    return jsonify({"predictions": preds})

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    app.run(host="0.0.0.0", port=port)
