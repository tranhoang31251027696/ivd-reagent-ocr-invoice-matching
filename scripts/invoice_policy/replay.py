"""Replay invoice-only REF whitespace normalization on the fixed 550 decisions."""
import collections
import csv
import datetime as dt
import importlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKG = HERE.parents[1]
DATA = PKG/'data/invoice_space_replay'
OUT = PKG/'results/invoice_space_replay'
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(HERE))
policy = importlib.import_module('reproduce_candidate_policies')
original_extract = policy.extract
inputs = json.loads((DATA/'inputs.json').read_text(encoding='utf-8'))
gt = json.loads((PKG/'data/ground_truth/ground_truth_tokens.json').read_text(encoding='utf-8'))
old_rows = list(csv.DictReader((PKG/'data/invoice_references/all275_case_decisions.csv').open(encoding='utf-8-sig',newline='')))
assert len(old_rows) == 550
old_by_key = {(r['engine'],r['image_id']):r for r in old_rows}

pattern = re.compile(r'\b([A-Z]{2,4})\s+(\d{3,6})\b')
keywords = {'REF','LOT','EXP','CAT','USE','BEST','BATCH'}
def invoice_extract(ocr):
    changed = []
    for item in ocr:
        value = item[0] if isinstance(item,(list,tuple)) else str(item)
        def compact(m):
            return m[0] if m[1].upper() in keywords else m[1]+m[2]
        value = pattern.sub(compact,value.upper())
        changed.append([value,*item[1:]] if isinstance(item,(list,tuple)) else value)
    return original_extract(changed)

rows=[]
for engine in ('paddleocr','mobile'):
    pred=json.loads((DATA/f'ocr_pre_{engine}.json').read_text(encoding='utf-8'))
    assert len(pred)==275
    for image_id,ocr in sorted(pred.items()):
        old=old_by_key[(engine,image_id)]
        policy.extract=original_extract
        _,old_dates,old_ranked=policy.rank(ocr,inputs['pool'])
        old_gate=policy.gate_row(old_ranked[0],old_dates,dt.date.fromisoformat(old_ranked[0]['invoice']['anchor']))
        assert old_gate['tier']==old['tier'],(engine,image_id)
        policy.extract=invoice_extract
        _,new_dates,new_ranked=policy.rank(ocr,inputs['pool'])
        selected=new_ranked[0]
        new_gate=policy.gate_row(selected,new_dates,dt.date.fromisoformat(selected['invoice']['anchor']))
        targets={x['token'].strip().upper() for x in gt[image_id]}
        ref_targets={re.sub(r'\s+','',t) if re.fullmatch(r'[A-Z]{2,4}\s+\d{3,6}',t) else t for t in targets}
        gt_dates={policy.date(t) for t in targets if policy.date(t)}
        supported=(selected['ref'] in ref_targets and selected['lot'] in targets and
                   policy.date(selected['invoice']['exp']) in gt_dates) if new_gate['tier']=='Tier 1' else ''
        rows.append({'engine':engine,'image_id':image_id,'old_tier':old_gate['tier'],'new_tier':new_gate['tier'],
                     'old_ref':old_ranked[0]['ref'],'new_ref':selected['ref'],
                     'old_lot':old_ranked[0]['lot'],'new_lot':selected['lot'],
                     'old_invoice_ref':old_ranked[0]['invoice']['ref'],
                     'new_invoice_ref':selected['invoice']['ref'],
                     'new_tier1_ref_lot_exp_membership_in_gt':supported})
policy.extract=original_extract
assert len(rows)==550
assert all(r['new_tier1_ref_lot_exp_membership_in_gt'] for r in rows if r['new_tier']=='Tier 1' and r['old_tier']!='Tier 1')
summary={'scope':'Invoice-only same-item REF whitespace normalization; OCR text scores unchanged',
         'decisions':550,'engines':{},
         'tier_changes':[r for r in rows if r['old_tier']!=r['new_tier']]}
for engine in ('paddleocr','mobile'):
    x=[r for r in rows if r['engine']==engine]
    summary['engines'][engine]={'old':dict(collections.Counter(r['old_tier'] for r in x)),
                                'new':dict(collections.Counter(r['new_tier'] for r in x))}
assert summary['engines']['paddleocr']['new']['Tier 1']==46
assert summary['engines']['mobile']['new']['Tier 1']==53
with (OUT/'all550.csv').open('w',encoding='utf-8-sig',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]))
    writer.writeheader();writer.writerows(rows)
(OUT/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
print(json.dumps({'decisions':550,'server_tier1':46,'mobile_tier1':53,
                  'tier_changes':len(summary['tier_changes'])},indent=2))
