"""Gradio demo (free to host on Hugging Face Spaces)."""
import os
import sys

import gradio as gr
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
for rel in ("..", "."):  # repo layout (app/..) and Space layout (app.py at root)
    sys.path.insert(0, os.path.join(HERE, rel, "src"))
import model

try:  # Hugging Face's free tier runs Gradio on ZeroGPU, which refuses to start without a @spaces.GPU function.
    import spaces

    @spaces.GPU
    def _zerogpu_placeholder():
        return 0
except ImportError:  # running locally / in CI
    pass

bundle = model.load()
X, y = model.load_data()
features = bundle["features"]
DEFAULT_T = float(bundle["threshold"])


def explain(row, threshold):
    p = float(model.predict_malignant_proba(bundle, row.to_frame().T)[0])
    flagged = p >= threshold
    verdict = "Flagged MALIGNANT" if flagged else "Predicted benign"
    contrib = pd.Series(model.contributions(bundle, row[features].values), index=features)
    top = contrib.reindex(contrib.abs().sort_values(ascending=False).index)[:10]
    plot = pd.DataFrame({"feature": top.index, "contribution": top.values})
    return verdict, {"malignant": p, "benign": 1 - p}, plot


def predict(source, idx, csv_file, threshold):
    if source == "Upload CSV (first row)":
        if csv_file is None:
            raise gr.Error("Upload a CSV with the 30 feature columns.")
        df = pd.read_csv(csv_file)
        missing = [f for f in features if f not in df.columns]
        if missing:
            raise gr.Error(f"Missing columns: {missing[:5]}...")
        row, truth = df.iloc[0][features].astype(float), "unknown"
    else:
        i = int(idx)
        row = X.iloc[i]
        truth = "malignant" if y.iloc[i] == model.MALIGNANT else "benign"
    verdict, probs, plot = explain(row, threshold)
    return f"{verdict}  (true label: {truth})", probs, plot


with gr.Blocks(title="Breast cancer classifier") as demo:
    gr.Markdown("# Breast cancer classifier\nEducational demo on the Wisconsin Diagnostic dataset. "
                "**Not a medical device.**")
    with gr.Row():
        with gr.Column():
            source = gr.Radio(["Example from dataset", "Upload CSV (first row)"], value="Example from dataset",
                              label="Input")
            idx = gr.Number(0, label="Dataset row index (0-568)", precision=0, minimum=0, maximum=len(X) - 1)
            csv_file = gr.File(label="CSV with the 30 feature columns", file_types=[".csv"])
            threshold = gr.Slider(0.01, 0.99, DEFAULT_T, step=0.01,
                                  label="Flag as malignant if P(malignant) >=",
                                  info=f"Default {DEFAULT_T} catches {model.TARGET_RECALL:.0%} of malignant cases "
                                       "(out-of-fold). Lower = fewer missed cancers, more false alarms.")
            btn = gr.Button("Predict", variant="primary")
        with gr.Column():
            verdict = gr.Textbox(label="Result")
            probs = gr.Label(label="Probabilities")
            chart = gr.BarPlot(x="feature", y="contribution", title="Top feature contributions "
                               "(negative -> malignant, positive -> benign)", x_label_angle=-45)
    btn.click(predict, [source, idx, csv_file, threshold], [verdict, probs, chart])

if __name__ == "__main__":
    demo.launch()
