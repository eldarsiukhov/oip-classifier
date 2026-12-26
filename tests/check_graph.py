"""Cross-check optimized inference against the original ONNX graph."""
from pathlib import Path
import sys

import numpy as np
from onnx.reference import ReferenceEvaluator

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import app

evaluator = ReferenceEvaluator("model/mnist-12.onnx")
rng = np.random.default_rng(42)
for image in [np.zeros(784), np.ones(784), rng.random(784), rng.normal(size=784)]:
    x = image.astype(np.float32).reshape(app.INPUT["shape"])
    expected = evaluator.run(None, {evaluator.input_names[0]: x})[0]
    np.testing.assert_allclose(app.predict(image), expected[0], rtol=2e-5, atol=1e-4)
print("All 4 inputs match ONNX ReferenceEvaluator")
