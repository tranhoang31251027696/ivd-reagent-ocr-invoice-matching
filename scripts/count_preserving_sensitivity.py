"""Retrospective exact-token sensitivity preserving repeated OCR source items.

Within-item duplicate extraction paths are deduplicated by the frozen extractor;
identical values emitted by distinct OCR items retain separate occurrences.
"""
import importlib.util
import json
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]
OUT = PKG / 'results/count_preserving'
OUT.mkdir(parents=True, exist_ok=True)
spec = importlib.util.spec_from_file_location('submitted_replay', PKG / 'run_all_evaluations.py')
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

gt = json.loads((PKG / 'data/ground_truth/ground_truth_tokens.json').read_text(encoding='utf-8'))
engines = ['paddleocr_server', 'paddleocr_mobile', 'easyocr', 'tesseract']
all_out = {'definition': 'Exact greedy one-to-one token matching. Source-item preservation deduplicates extraction paths within each OCR item but retains identical values across distinct OCR items. Archived baseline deduplicates across the image. This is a measurement sensitivity, not verified physical instance detection.', 'engines': {}}

def score(gt_values, pred_values):
    used = [False] * len(pred_values)
    tp = 0
    for target in gt_values:
        for j, value in enumerate(pred_values):
            if not used[j] and value == target:
                used[j] = True
                tp += 1
                break
    return tp, len(pred_values) - tp, len(gt_values) - tp

for engine in engines:
    preds = json.loads((PKG / f'data/frozen_predictions/{engine}.json').read_text(encoding='utf-8'))
    assert set(preds) == set(gt)
    totals = {'archived_global_dedup': [0, 0, 0], 'source_item_preserving': [0, 0, 0]}
    cases = []
    for image_id, items in gt.items():
        targets = [str(item['token']).strip().upper() for item in items]
        raw = preds[image_id]
        global_dedup = [value.strip().upper() for value in mod.extract_keywords_and_patterns(raw)]
        source_preserving = [value.strip().upper() for item in raw for value in mod.extract_keywords_and_patterns([item])]
        pair = {'image_id': image_id, 'gt_instances': len(targets), 'dedup_candidates': len(global_dedup), 'preserved_candidates': len(source_preserving)}
        for key, values in [('archived_global_dedup', global_dedup), ('source_item_preserving', source_preserving)]:
            result = score(targets, values)
            for i in range(3): totals[key][i] += result[i]
            pair[key] = dict(zip(['tp', 'fp', 'fn'], result))
        cases.append(pair)
    summary = {}
    for key, (tp, fp, fn) in totals.items():
        precision = tp / (tp + fp) if tp + fp else 0
        recall = tp / (tp + fn) if tp + fn else 0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
        summary[key] = {'tp': tp, 'fp': fp, 'fn': fn, 'candidates': tp + fp, 'precision': precision, 'recall': recall, 'f1': f1}
    all_out['engines'][engine] = summary
    (OUT / f'count_preserving_{engine}_cases.json').write_text(json.dumps(cases, indent=2), encoding='utf-8')

print(json.dumps(all_out, indent=2))
assert all_out['engines']['paddleocr_server']['archived_global_dedup']['tp'] == 736
assert all_out['engines']['paddleocr_server']['archived_global_dedup']['candidates'] == 766
(OUT / 'count_preserving_summary.json').write_text(json.dumps(all_out, indent=2), encoding='utf-8')
