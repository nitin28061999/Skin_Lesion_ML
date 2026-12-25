import sys
import numpy as np

sys.path.insert(0, "/mnt/c/Dev/skin-lesion-ensemble")

from report import scores
from common import CLASSES

y = np.array([0, 1, 2] * 4)

p = np.array([
    [0.90, 0.05, 0.05],
    [0.05, 0.90, 0.05],
    [0.05, 0.05, 0.90],
] * 4)

result = scores("Synthetic_Test", y, p)

print("Classes:", CLASSES)
print("Metrics:", result)

assert result["Accuracy"] == 1.0
assert result["Balanced accuracy"] == 1.0
assert result["F1"] == 1.0
assert result["Melanoma recall"] == 1.0
assert result["ROC AUC"] == 1.0

print("REPORT METRICS PASS")
