"""
Decision Gating Module — Multi-Tier Rule-Based Receiving Architecture (Algorithm 2)
Implements four deterministic gating tiers:
  - Tier 1 : Automated Acceptance (Exact match & valid shelf life)
  - Tier 2 : Optical Review Flag (Equivalence under known optical confusion pairs)
  - Tier 3a: Visual Review Flag (Heuristic match score >= 0.50, ambiguity / non-match)
  - Tier 3b: Disagreement / Non-Acceptance (Score < 0.50 or non-indexed reference)
"""

import difflib
import re
from datetime import datetime


def compute_candidate_score(cand_refs, cand_lots, inv_ref, inv_lot):
    """Calculate candidate match score S = 0.4 * Ratio(REF) + 0.6 * Ratio(LOT)."""
    best_ref = max([(difflib.SequenceMatcher(None, t, inv_ref.upper()).ratio(), t) for t in cand_refs], default=(0.0, ''))
    best_lot = max([(difflib.SequenceMatcher(None, t, inv_lot.upper()).ratio(), t) for t in cand_lots], default=(0.0, ''))
    score = 0.4 * best_ref[0] + 0.6 * best_lot[0]
    return score, best_ref[1], best_lot[1]


def evaluate_gate(score, ref, lot, exp_str, inv_ref, inv_lot, inv_exp_str, intake_date=None, min_shelf_days=90):
    """Evaluate Algorithm 2 multi-tier decision gating."""
    if intake_date is None:
        intake_date = datetime(2026, 3, 2).date()

    if score < 0.50 or not ref or not lot or not exp_str:
        return 'Tier 3b' if score < 0.50 else 'Tier 3a'

    exp_clean = exp_str.replace('/', '-')
    inv_clean = inv_exp_str.replace('/', '-')

    if len(exp_clean) == 7:
        exp_parsed = datetime.strptime(exp_clean + "-28", "%Y-%m-%d").date()
    else:
        exp_parsed = datetime.strptime(exp_clean, "%Y-%m-%d").date()

    if len(inv_clean) == 7:
        inv_parsed = datetime.strptime(inv_clean + "-28", "%Y-%m-%d").date()
    else:
        inv_parsed = datetime.strptime(inv_clean, "%Y-%m-%d").date()

    days_rem = (exp_parsed - intake_date).days
    shelf_ok = (days_rem >= min_shelf_days)

    ref_exact = (ref.upper() == inv_ref.upper())
    lot_exact = (lot.upper() == inv_lot.upper())
    date_exact = (exp_clean == inv_clean)

    if ref_exact and lot_exact and date_exact and shelf_ok:
        return 'Tier 1'

    # Check Tier 2 optical confusion pairs: O/0, I/1, S/5, B/8, Z/2, G/6
    confusions = [('O', '0'), ('I', '1'), ('S', '5'), ('B', '8'), ('Z', '2'), ('G', '6')]

    def equiv(s1, s2):
        if len(s1) != len(s2):
            return False
        for c1, c2 in zip(s1.upper(), s2.upper()):
            if c1 == c2:
                continue
            pair = (c1, c2)
            pair_rev = (c2, c1)
            if pair not in confusions and pair_rev not in confusions:
                return False
        return True

    ref_eq = equiv(ref, inv_ref)
    lot_eq = equiv(lot, inv_lot)

    if ref_eq and lot_eq and date_exact and shelf_ok:
        return 'Tier 2'

    return 'Tier 3a'
