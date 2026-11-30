"""Replay fixed OCR against the original and expanded parsed invoice pools.

Install next to package/scripts/invoice_policy as
package/scripts/invoice_expansion/replay.py and run from any directory.
"""
import collections
import csv
import datetime as dt
import json
import re
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PKG / "scripts" / "invoice_policy"))
import reproduce_candidate_policies as policy

DATA = PKG / "data"
OUT = PKG / "results" / "invoice_expansion"
OUT.mkdir(parents=True, exist_ok=True)
original_extract = policy.extract
space_pattern = re.compile(r"\b([A-Z]{2,4})\s+(\d{3,6})\b")
keywords = {"REF", "LOT", "EXP", "CAT", "USE", "BEST", "BATCH"}

def invoice_extract(ocr):
    adjusted = []
    for item in ocr:
        value = item[0] if isinstance(item, (list, tuple)) else str(item)
        def compact(m):
            return m.group(0) if m.group(1).upper() in keywords else m.group(1) + m.group(2)
        value = space_pattern.sub(compact, value.upper())
        adjusted.append([value, *item[1:]] if isinstance(item, (list, tuple)) else value)
    return original_extract(adjusted)

old_pool = json.loads((DATA / "invoice_space_replay" / "inputs.json").read_text(encoding="utf-8"))["pool"]
documents = json.loads((DATA / "invoice_expansion" / "new_invoice_rows_anonymized.json").read_text(encoding="utf-8"))["documents"]
new_rows = []
for doc in documents:
    assert doc["invoice_date"] and doc["source_sha256"]
    for row_index, row in enumerate(doc["rows"]):
        assert policy.date(row["exp"])
        new_rows.append({"ref": row["ref"], "lot": row["lot"], "exp": row["exp"],
                         "source_sha": doc["source_sha256"], "source_row": row_index,
                         "anchor": doc["invoice_date"], "source_document": doc["document_id"]})
pool = old_pool + new_rows
assert len(documents) == 9 and len(old_pool) == 29 and len(new_rows) == 31 and len(pool) == 60

gt = json.loads((DATA / "ground_truth" / "ground_truth_tokens.json").read_text(encoding="utf-8"))
old_triads = {(r["ref"], r["lot"], policy.date(r["exp"])) for r in old_pool}
new_triads = {(r["ref"], r["lot"], policy.date(r["exp"])) for r in pool}

def stratum(annotations, triads):
    source = {x["token"].strip().upper() for x in annotations}
    toks = {re.sub(r"\s+", "", t) if re.fullmatch(r"[A-Z]{2,4}\s+\d{3,6}", t) else t for t in source}
    refs = {t for t in toks if re.fullmatch(r"[A-Z]{2,4}\d{3,6}", t)}
    lots = {t for t in toks if any(c.isdigit() for c in t) and any(c.isalpha() for c in t)
            and t not in refs and policy.date(t) is None}
    dates = {policy.date(t) for t in toks if policy.date(t)}
    if any(ref in refs and lot in lots and exp in dates for ref, lot, exp in triads):
        return "reference_covered"
    if not (refs and lots and dates):
        return "incomplete_lexical_gt"
    return "no_full_triad_reference"

old_strata = {pid: stratum(a, old_triads) for pid, a in gt.items()}
new_strata = {pid: stratum(a, new_triads) for pid, a in gt.items()}
assert collections.Counter(old_strata.values()) == {"reference_covered": 56, "incomplete_lexical_gt": 132, "no_full_triad_reference": 87}

def decide(ocr, rows, compact_ref):
    policy.extract = invoice_extract if compact_ref else original_extract
    _, dates, ranked = policy.rank(ocr, rows)
    chosen = ranked[0]
    gate = policy.gate_row(chosen, dates, dt.date.fromisoformat(chosen["invoice"]["anchor"]))
    row = chosen["invoice"]
    return {"tier": gate["tier"], "reason": gate["primary_reason"],
            "score": chosen["score"], "ocr_ref": chosen["ref"], "ocr_lot": chosen["lot"],
            "invoice_ref": row["ref"], "invoice_lot": row["lot"], "invoice_exp": row["exp"],
            "invoice_sha": row["source_sha"], "invoice_document": row.get("source_document", "primary_pool")}

cases = []
for engine in ("paddleocr", "mobile"):
    ocr = json.loads((DATA / "invoice_space_replay" / f"ocr_pre_{engine}.json").read_text(encoding="utf-8"))
    assert set(ocr) == set(gt) and len(ocr) == 275
    for pid, items in sorted(ocr.items()):
        before = decide(items, old_pool, False)
        after = decide(items, pool, False)
        before_space = decide(items, old_pool, True)
        after_space = decide(items, pool, True)
        cases.append({"engine": engine, "image_id": pid,
                      "old_stratum": old_strata[pid], "expanded_stratum": new_strata[pid],
                      **{f"old_{k}": v for k, v in before.items()},
                      **{f"expanded_{k}": v for k, v in after.items()},
                      "old_space_tier": before_space["tier"],
                      "expanded_space_tier": after_space["tier"]})
policy.extract = original_extract
assert len(cases) == 550

baseline = {(r["engine"], r["image_id"]): r["tier"] for r in csv.DictReader((DATA / "invoice_references" / "all275_case_decisions.csv").open(encoding="utf-8-sig", newline=""))}
assert len(baseline) == 550
assert all(r["old_tier"] == baseline[(r["engine"], r["image_id"])] for r in cases)

summary = {"old_rows": 29, "expanded_rows": 60, "old_unique_triads": len(old_triads),
           "expanded_unique_triads": len(new_triads),
           "old_strata": dict(collections.Counter(old_strata.values())),
           "expanded_strata": dict(collections.Counter(new_strata.values())),
           "newly_covered_images": sorted(pid for pid in gt if old_strata[pid] != "reference_covered" and new_strata[pid] == "reference_covered"),
           "engines": {}}
for engine in ("paddleocr", "mobile"):
    group = [r for r in cases if r["engine"] == engine]
    summary["engines"][engine] = {
        "old_tiers": dict(collections.Counter(r["old_tier"] for r in group)),
        "expanded_tiers": dict(collections.Counter(r["expanded_tier"] for r in group)),
        "old_space_tiers": dict(collections.Counter(r["old_space_tier"] for r in group)),
        "expanded_space_tiers": dict(collections.Counter(r["expanded_space_tier"] for r in group)),
        "tier_changes": sum(r["old_tier"] != r["expanded_tier"] for r in group),
    }
assert [summary["engines"][e]["expanded_tiers"].get("Tier 1", 0) for e in ("paddleocr", "mobile")] == [55, 53]
assert [summary["engines"][e]["expanded_space_tiers"].get("Tier 1", 0) for e in ("paddleocr", "mobile")] == [55, 62]

with (OUT / "decisions_550.csv").open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(cases[0]))
    writer.writeheader()
    writer.writerows(cases)
(OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(summary, indent=2, ensure_ascii=False))
