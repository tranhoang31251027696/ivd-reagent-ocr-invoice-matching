import re,csv,json,datetime as dt,difflib,collections
from pathlib import Path
from frozen_extractor import extract_keywords_and_patterns as extract
def date(s):
    for fmt, pat in [('%Y-%m-%d', '\\d{4}-\\d{2}-\\d{2}'), ('%d-%m-%Y', '\\d{1,2}-\\d{1,2}-\\d{4}'), ('%y%m%d', '\\d{6}')]:
        s = s.strip().replace('/', '-')
        if re.fullmatch(pat, s):
            try:
                return dt.datetime.strptime(s, fmt).date()
            except ValueError:
                return None
    return None

def optical(a, b):
    ds = [frozenset((x, y)) for x, y in zip(a, b) if x != y]
    return len(a) == len(b) and len(ds) == 1 and (ds[0] in {frozenset(x) for x in ['O0', 'I1', 'S5', 'B8', 'Z2', 'G6']})

def rank(ocr, rows):
    toks = [t.upper().strip() for t in extract(ocr)]
    dates = {date(t) for t in toks if date(t)}
    refs = sorted({t for t in toks if re.fullmatch('[A-Z]{2,4}\\d{3,6}', t)})
    lots = sorted({t for t in toks if any((x.isdigit() for x in t)) and any((x.isalpha() for x in t)) and (t not in refs) and (date(t) is None)})
    out = []
    for i, row in enumerate(rows):
        best = lambda pool, tar: max([(difflib.SequenceMatcher(None, t, tar.upper()).ratio(), t) for t in pool], default=(0.0, ''))
        a, ref = best(refs, row['ref'])
        b, lot = best(lots, row['lot'])
        out.append(dict(row_index=i, score=0.4 * a + 0.6 * b, ref=ref, lot=lot, invoice=row))
    out.sort(key=lambda c: (-c['score'], c['invoice']['ref'], c['invoice']['lot'], c['invoice']['exp']))
    return (toks, dates, out)

def gate_row(c, dates, intake):
    row = c['invoice']
    exp = next(iter(dates)) if len(dates) == 1 else None
    ie = date(row['exp'])
    flags = dict(retrieval_below_threshold=c['score'] < 0.5, missing_ref=not c['ref'], missing_lot=not c['lot'], no_valid_full_date=len(dates) == 0, multiple_full_dates=len(dates) > 1, invalid_invoice_date=ie is None, short_shelf_life=exp is not None and (exp - intake).days < 90, ref_disagreement=bool(c['ref']) and c['ref'] != row['ref'], lot_disagreement=bool(c['lot']) and c['lot'] != row['lot'], expiry_disagreement=exp is not None and ie is not None and (exp != ie))
    if flags['retrieval_below_threshold']:
        tier, reason = ('Tier 3a', 'retrieval')
    elif flags['missing_ref'] or flags['missing_lot'] or len(dates) != 1:
        tier, reason = ('Tier 3a', 'mandatory_field_or_date')
    elif ie is None:
        tier, reason = ('Tier 3a', 'invalid_invoice_date')
    elif flags['short_shelf_life']:
        tier, reason = ('Tier 3b', 'short_shelf_life')
    elif c['ref'] == row['ref'] and c['lot'] == row['lot'] and (exp == ie):
        tier, reason = ('Tier 1', 'exact_fields_and_shelf_life')
    elif exp == ie and sum([c['ref'] == row['ref'], c['lot'] == row['lot']]) == 1 and (optical(c['ref'], row['ref']) or optical(c['lot'], row['lot'])):
        tier, reason = ('Tier 2', 'optical_code_review')
    else:
        tier, reason = ('Tier 3b', 'observed_field_disagreement')
    return dict(tier=tier, primary_reason=reason, flags=flags)

def policies(ocr, rows, intake):
    toks, dates, ranked = rank(ocr, rows)
    if not ranked:
        base = dict(tier='Tier 3a', primary_reason='no_rows', flags={'no_parsed_rows': True})
        return (base, dict(base), dict(tokens=toks, dates=[], ranked=[], exact_rows=[], optical_rows=[]))
    baseline = gate_row(ranked[0], dates, intake)
    judged = [(c, gate_row(c, dates, intake)) for c in ranked if c['score'] >= 0.5]
    exact = [c['row_index'] for c, g in judged if g['tier'] == 'Tier 1']
    opt = [c['row_index'] for c, g in judged if g['tier'] == 'Tier 2']
    alternative = dict(baseline)
    if len(exact) == 1:
        alternative = dict(tier='Tier 1', primary_reason='unique_exact_passing_invoice_row', flags=baseline['flags'])
    elif len(exact) > 1:
        alternative = dict(tier='Tier 2', primary_reason='multiple_exact_passing_rows_review_only', flags=baseline['flags'])
    elif opt:
        alternative = dict(tier='Tier 2', primary_reason='optical_candidate_review_only', flags=baseline['flags'])
    return (baseline, alternative, dict(tokens=toks, dates=sorted((x.isoformat() for x in dates)), ranked=ranked, exact_rows=exact, optical_rows=opt))
if __name__ == '__main__':
    root=Path(__file__).resolve().parent
    source=json.loads((root/'portable_inputs.json').read_text(encoding='utf-8'))
    counts=collections.defaultdict(collections.Counter)
    for c in source:
        a,b,_=policies(c['ocr'],c['rows'],dt.date.fromisoformat(c['intake']))
        counts[(c['engine'],c['group'],'top1')][a['tier']]+=1
        counts[(c['engine'],c['group'],'all_candidates')][b['tier']]+=1
    expected=list(csv.DictReader((root/'candidate_policy_summary.csv').open(encoding='utf-8-sig')))
    for r in expected:
        ct=counts[(r['engine'],r['group'],r['policy'])]
        for field,tier in [('tier1','Tier 1'),('tier2','Tier 2'),('tier3a','Tier 3a'),('tier3b','Tier 3b')]:
            assert ct[tier]==int(r[field]),(r,ct)
    print('PASS: all candidate-policy summary counts reproduced from frozen raw OCR and parsed rows')
