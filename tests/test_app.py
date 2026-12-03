import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import gradio_app


def test_predict_flags_known_malignant_row():
    verdict, probs, plot = gradio_app.predict("Example from dataset", 0, None, gradio_app.DEFAULT_T)
    assert "MALIGNANT" in verdict
    assert abs(sum(probs.values()) - 1) < 1e-6
    assert len(plot) == 10
