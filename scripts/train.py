"""Train the production model and save it to models/model.joblib."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import model  # noqa: E402

bundle = model.train()
model.save(bundle)
print(f"saved model, malignant threshold = {bundle['threshold']}")
