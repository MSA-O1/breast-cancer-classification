import os
import sys

import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import model  # noqa: E402

st.set_page_config(page_title="Breast Cancer Classifier", page_icon="🩺", layout="wide")
st.title("Breast cancer classifier")
st.warning("Educational demo on the Wisconsin Diagnostic dataset. **Not a medical device.**")


@st.cache_resource
def get_bundle():
    return model.load()


@st.cache_data
def get_data():
    return model.load_data()


bundle, (X, y) = get_bundle(), get_data()
features = bundle["features"]

st.sidebar.header("Decision threshold")
threshold = st.sidebar.slider(
    "Flag as malignant if P(malignant) >=", 0.01, 0.99, float(bundle["threshold"]), 0.01,
    help=f"Default {bundle['threshold']} is tuned to catch {model.TARGET_RECALL:.0%} of malignant cases (out-of-fold).")
st.sidebar.caption("Lower = fewer missed cancers but more false alarms.")

st.subheader("1. Choose or enter a tumour")
source = st.radio("Input", ["Example from dataset", "Upload CSV (30 feature columns)"], horizontal=True)
if source == "Example from dataset":
    idx = st.number_input("Row index", 0, len(X) - 1, 0)
    row = X.iloc[int(idx)]
    st.caption(f"True label for this example: **{'malignant' if y.iloc[int(idx)] == model.MALIGNANT else 'benign'}**")
    with st.expander("Edit feature values"):
        cols = st.columns(3)
        vals = {f: cols[i % 3].number_input(f, value=float(row[f]), format="%.5f") for i, f in enumerate(features)}
    data = pd.DataFrame([vals])
else:
    up = st.file_uploader("CSV", type="csv")
    if up is None:
        st.stop()
    data = pd.read_csv(up)
    missing = [f for f in features if f not in data.columns]
    if missing:
        st.error(f"Missing columns: {missing[:5]}...")
        st.stop()

st.subheader("2. Prediction")
p_mal = model.predict_malignant_proba(bundle, data)
for i, p in enumerate(p_mal[:5]):
    flagged = p >= threshold
    c1, c2 = st.columns(2)
    c1.metric(f"Sample {i}: P(malignant)", f"{p:.1%}")
    (c2.error if flagged else c2.success)("Flagged MALIGNANT" if flagged else "Predicted benign")
    contrib = pd.Series(model.contributions(bundle, data.iloc[i][features].values), index=features)
    top = contrib.reindex(contrib.abs().sort_values(ascending=False).index)[:10]
    st.caption("Top feature contributions (negative pushes towards malignant, positive towards benign)")
    st.bar_chart(top.iloc[::-1])
