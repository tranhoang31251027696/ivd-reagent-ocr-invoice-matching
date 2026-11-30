"""Reconcile the zero-change strict correction audit with the current reference."""
import json
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PKG))
import run_all_evaluations as evaluation

data = PKG / "data"
results = PKG / "results" / "r1_diagnostics"
legacy = json.loads((results / "constrained_correction_legacy_1078gt.json").read_text(encoding="utf-8"))
assert legacy["changes"] == []
assert all(row["changes"] == 0 and row["baseline"] == row["constrained"] for row in legacy["summary"])
assert all(row["baseline"]["tp"] + row["baseline"]["fn"] == 1078 for row in legacy["summary"])

gt = json.loads((data / "ground_truth" / "ground_truth_tokens.json").read_text(encoding="utf-8"))
assert len(gt) == 275 and sum(map(len, gt.values())) == 1098
engines = {
    "paddleocr_server": "paddleocr_server.json",
    "paddleocr_mobile": "paddleocr_mobile.json",
    "easyocr": "easyocr.json",
    "tesseract": "tesseract.json",
}
current = {}
for name, filename in engines.items():
    metrics = evaluation.evaluate_engine(name, str(data / "frozen_predictions" / filename), gt)
    current[name] = {
        "baseline_tp": metrics["TP"],
        "baseline_fp": metrics["Candidates"] - metrics["TP"],
        "baseline_fn": 1098 - metrics["TP"],
        "baseline_exact_f1": round(metrics["Instance_F1"], 4),
        "strict_rule_changes_in_archived_run": 0,
        "strict_rule_exact_f1_on_current_reference": round(metrics["Instance_F1"], 4),
    }
assert [current[n]["baseline_exact_f1"] for n in engines] == [0.7897, 0.7330, 0.6766, 0.4378]
out = {
    "reference_instances": 1098,
    "note": "The archived strict rule made no OCR candidate changes. Its old F1 values used the superseded 1078-instance reference. Unchanged frozen predictions scored by the current Table 3 matcher equal the current Table 3 baselines; this does not test a wider correction rule.",
    "engines": current,
}
(results / "constrained_correction_current_1098gt.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print(json.dumps(out, indent=2))
