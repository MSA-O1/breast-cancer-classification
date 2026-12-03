import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import gradio_app



def test_example_flags_known_malignant_row():
    verdict, probs, plot, table = gradio_app.predict(
        gradio_app.EXAMPLE, 0, None, gradio_app.DEFAULT_T, *[0.0] * 30)
    assert "MALIGNANT" in verdict
    assert abs(sum(probs.values()) - 1) < 1e-6
    assert len(plot) == 10 and table.empty


def test_manual_inputs_match_example_row():
    vals = gradio_app.fill_from_example(0)
    assert len(vals) == 30
    verdict, *_ = gradio_app.predict(gradio_app.MANUAL, 0, None, gradio_app.DEFAULT_T, *vals)
    assert "MALIGNANT" in verdict


def test_csv_batch(tmp_path):
    path = tmp_path / "rows.csv"
    gradio_app.X.iloc[[0, 500]].to_csv(path, index=False)
    verdict, probs, plot, table = gradio_app.predict(gradio_app.UPLOAD, 0, str(path), gradio_app.DEFAULT_T)
    assert list(table["result"]) == ["MALIGNANT", "benign"]
