# app.py
import joblib
import pandas as pd
import gradio as gr
import os

MODEL_PATH = "models/model.joblib"

# load model
model = joblib.load(MODEL_PATH)

FEATURE_ORDER = ["cpu_request","mem_request","cpu_limit","mem_limit","runtime_minutes","controller_kind"]

def predict_single(cpu_request, mem_request, cpu_limit, mem_limit, runtime_minutes, controller_kind):
    row = {
        "cpu_request": cpu_request,
        "mem_request": mem_request,
        "cpu_limit": cpu_limit,
        "mem_limit": mem_limit,
        "runtime_minutes": runtime_minutes,
        "controller_kind": controller_kind
    }
    df = pd.DataFrame([row], columns=FEATURE_ORDER)
    pred = model.predict(df)[0]
    return float(pred)

def predict_batch(json_list_str):
    # expects JSON list string: [{...}, {...}]
    import json
    data = json.loads(json_list_str)
    rows = []
    for inst in data:
        rows.append([inst.get(k) for k in FEATURE_ORDER])
    df = pd.DataFrame(rows, columns=FEATURE_ORDER)
    preds = model.predict(df).tolist()
    return preds

with gr.Blocks() as demo:
    gr.Markdown("# CPU Usage Prediction")
    with gr.Row():
        with gr.Column():
            cpu_request = gr.Number(value=0.1, label="cpu_request")
            mem_request = gr.Number(value=256, label="mem_request")
            cpu_limit = gr.Number(value=0.2, label="cpu_limit")
            mem_limit = gr.Number(value=512, label="mem_limit")
            runtime_minutes = gr.Number(value=30, label="runtime_minutes")
            controller_kind = gr.Textbox(value="Deployment", label="controller_kind")
            predict_btn = gr.Button("Predict Single")
            out_single = gr.Number(label="Prediction")
        with gr.Column():
            gr.Markdown("### Batch (JSON list)")
            batch_text = gr.Textbox(lines=6, value='[{\"cpu_request\":0.1,\"mem_request\":256,\"cpu_limit\":0.2,\"mem_limit\":512,\"runtime_minutes\":30,\"controller_kind\":\"Deployment\"}]', label="JSON list")
            batch_btn = gr.Button("Predict Batch")
            out_batch = gr.JSON()

    predict_btn.click(fn=predict_single, inputs=[cpu_request, mem_request, cpu_limit, mem_limit, runtime_minutes, controller_kind], outputs=out_single)
    batch_btn.click(fn=predict_batch, inputs=batch_text, outputs=out_batch)

if __name__ == "__main__":
    demo.launch()
