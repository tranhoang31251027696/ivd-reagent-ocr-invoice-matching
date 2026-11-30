"""Verify final transcription agreement on the supplied 50-image sample."""
import json
from pathlib import Path
root = Path(__file__).resolve().parents[1]
folder = root/'data/annotation_audit'
author = json.loads((folder/'author_final_50.json').read_text(encoding='utf-8'))
second = {x['image_id']: x for x in json.loads((folder/'annotator2_50_results.json').read_text(encoding='utf-8'))['annotations']}
assert set(author) == set(second) and len(author) == 50
total = exact = 0
for image_id, boxes in author.items():
    other = {x['box_id']: x for x in second[image_id]['boxes']}
    assert len(other) == len(boxes)
    for box in boxes:
        total += 1
        exact += box['text'] == other[box['box_id']]['text']
assert total == exact == 205
print(f'Final sample transcription agreement: {exact}/{total}; 50 images. This is after two author corrections.')
