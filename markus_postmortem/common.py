"""Shared helpers for the MarkUs post-mortem scripts (run from any folder)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "csc311_project_training_202609.csv"
TMP = Path(__file__).resolve().parent / "results"
TMP.mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT / "submissions" / "prediction"))
sys.path.insert(1, str(ROOT / "methodology"))

import pred                                     # noqa: E402  (the submitted pred.py)
import features as F                            # noqa: E402  (training feature code)

SPORTS = ["Soccer", "Baseball", "Basketball"]
MARKUS = {"Soccer": 10 / 12, "Baseball": 12 / 12, "Basketball": 1 / 12}   # inferred, see WRITEUP.md


def per_class(p, y):
    """Overall accuracy, per-sport recall and what the wrong rows were predicted as."""
    p, y = np.asarray(p), np.asarray(y)
    rec = " ".join(f"{s[:4]} {100 * np.mean(p[y == s] == s):3.0f}%" for s in SPORTS)
    wrong = pd.Series(p[p != y]).value_counts().to_dict()
    return f"{100 * np.mean(p == y):5.1f}%   {rec}   wrong rows predicted as {wrong}"
