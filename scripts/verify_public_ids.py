"""Verify public-ID GT and archived-ID GT yield identical exact OCR counts."""
import csv
import importlib.util
import json
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]
PUBLIC_GT = PKG / 'data/ground_truth/public_ids/ground_truth_tokens_renamed.json'
MAP = PKG / 'data/image_id_crosswalk.csv'
OUT = PKG / 'results/renamed_gt_equivalence.json'
OUT.parent.mkdir(parents=True, exist_ok=True)
spec = importlib.util.spec_from_file_location('runner', PKG / 'run_all_evaluations.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)

rows = list(csv.DictReader(MAP.open(encoding='utf-8', newline='')))
mapping = {row['archived_id']: row['public_id'] for row in rows}
old_gt = json.loads((PKG / 'data/ground_truth/ground_truth_tokens.json').read_text(encoding='utf-8'))
new_gt = json.loads(PUBLIC_GT.read_text(encoding='utf-8'))
assert len(mapping) == len(old_gt) == len(new_gt) == 275
assert all(old_gt[old] == new_gt[new] for old, new in mapping.items())

def exact_counts(gt, preds):
    tp = fp = fn = 0
    for image_id, items in gt.items():
        targets = [str(item['token']).strip().upper() for item in items]
        candidates = [value.strip().upper() for value in runner.extract_keywords_and_patterns(preds[image_id])]
        used = [False] * len(candidates)
        matched = 0
        for target in targets:
            for j, value in enumerate(candidates):
                if not used[j] and target == value:
                    used[j] = True
                    matched += 1
                    break
        tp += matched
        fp += len(candidates) - matched
        fn += len(targets) - matched
    return {'tp': tp, 'fp': fp, 'fn': fn}

result = {'image_ids': 275, 'reference_instances': sum(map(len, new_gt.values())),
          'semantic_gt_identical_after_mapping': True, 'engines': {}}
for engine in ['paddleocr_server', 'paddleocr_mobile', 'easyocr', 'tesseract']:
    old_preds = json.loads((PKG / f'data/frozen_predictions/{engine}.json').read_text(encoding='utf-8'))
    new_preds = {mapping[old]: old_preds[old] for old in old_preds}
    baseline = exact_counts(old_gt, old_preds)
    aliased = exact_counts(new_gt, new_preds)
    assert baseline == aliased
    result['engines'][engine] = {'archived_ids': baseline, 'public_ids': aliased, 'delta': {'tp': 0, 'fp': 0, 'fn': 0}}
assert result['engines']['paddleocr_server']['public_ids'] == {'tp': 736, 'fp': 30, 'fn': 362}
OUT.write_text(json.dumps(result, indent=2), encoding='utf-8')
print(json.dumps(result, indent=2))
