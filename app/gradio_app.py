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


MEDIANS = X.median()
MANUAL, EXAMPLE, UPLOAD = "Enter values manually", "Example from dataset", "Upload CSV"
GROUPS = {
    "Mean values": [f for f in features if f.startswith("mean ")],
    "Standard error values": [f for f in features if f.endswith(" error")],
    "Worst values": [f for f in features if f.startswith("worst ")],
}


def explain(row, threshold):
    p = float(model.predict_malignant_proba(bundle, row.to_frame().T)[0])
    verdict = "Flagged MALIGNANT" if p >= threshold else "Predicted benign"
    contrib = pd.Series(model.contributions(bundle, row[features].values), index=features)
    top = contrib.reindex(contrib.abs().sort_values(ascending=False).index)[:10]
    plot = pd.DataFrame({"feature": top.index, "contribution": top.values})
    return verdict, {"malignant": p, "benign": 1 - p}, plot


def fill_from_example(idx):
    """Copy a dataset row into the 30 input boxes so it can be edited."""
    row = X.iloc[int(idx)]
    return [float(row[f]) for f in features]


def predict(source, idx, csv_file, threshold, *values):
    table = pd.DataFrame()
    if source == UPLOAD:
        if csv_file is None:
            raise gr.Error("Upload a CSV with the 30 feature columns (one row per tumour).")
        df = pd.read_csv(csv_file)
        missing = [f for f in features if f not in df.columns]
        if missing:
            raise gr.Error(f"Missing columns: {missing[:5]}...")
        df = df[features].astype(float)
        p_all = model.predict_malignant_proba(bundle, df)
        table = pd.DataFrame({"row": range(len(df)), "P(malignant)": p_all.round(4),
                              "result": ["MALIGNANT" if p >= threshold else "benign" for p in p_all]})
        row, note = df.iloc[0], f"showing details for row 0 of {len(df)} (full list in the table below)"
    elif source == EXAMPLE:
        i = int(idx)
        row = X.iloc[i]
        note = f"true label: {'malignant' if y.iloc[i] == model.MALIGNANT else 'benign'}"
    else:
        if any(v is None for v in values):
            raise gr.Error("Fill in all 30 feature values.")
        row, note = pd.Series(values, index=features, dtype=float), "values entered manually"
    verdict, probs, plot = explain(row, threshold)
    return f"{verdict}  ({note})", probs, plot, table


with gr.Blocks(title="Breast cancer classifier") as demo:
    gr.Markdown("# Breast cancer classifier\n\nEducational demo on the Wisconsin Diagnostic dataset. "
                "**Not a medical device.**")
    with gr.Row():
        with gr.Column(scale=3):
            source = gr.Radio([MANUAL, EXAMPLE, UPLOAD], value=MANUAL, label="Input method")
            with gr.Group(visible=True) as manual_box:
                boxes = {}
                for title, group in GROUPS.items():
                    with gr.Accordion(title, open=(title == "Mean values")):
                        for f in group:
                            boxes[f] = gr.Number(float(MEDIANS[f]), label=f)
            with gr.Group(visible=False) as example_box:
                idx = gr.Number(0, label="Dataset row index (0-568)", precision=0, minimum=0, maximum=len(X) - 1)
                fill_btn = gr.Button("Copy this row into the manual inputs")
            with gr.Group(visible=False) as upload_box:
                csv_file = gr.File(label="CSV with the 30 feature columns (one row per tumour)",
                                   file_types=[".csv"])
            threshold = gr.Slider(0.01, 0.99, DEFAULT_T, step=0.01,
                                  label="Flag as malignant if P(malignant) >=",
                                  info=f"Default {DEFAULT_T} catches {model.TARGET_RECALL:.0%} of malignant cases "
                                       "(out-of-fold). Lower = fewer missed cancers, more false alarms.")
            btn = gr.Button("Predict", variant="primary")
        with gr.Column(scale=2):
            verdict = gr.Textbox(label="Result")
            probs = gr.Label(label="Probabilities")
            chart = gr.BarPlot(x="feature", y="contribution", title="Top feature contributions "
                               "(negative -> malignant, positive -> benign)", x_label_angle=-45)
            table = gr.Dataframe(label="All CSV rows", interactive=False)

    def toggle(choice):
        return (gr.update(visible=choice == MANUAL), gr.update(visible=choice == EXAMPLE),
                gr.update(visible=choice == UPLOAD))

    ordered_inputs = [boxes[f] for f in features]  # model feature order

    source.change(toggle, source, [manual_box, example_box, upload_box])
    fill_btn.click(lambda i: [gr.update(value=v) for v in fill_from_example(i)], idx, ordered_inputs)
    btn.click(predict, [source, idx, csv_file, threshold, *ordered_inputs], [verdict, probs, chart, table])

if __name__ == "__main__":
    demo.launch()
