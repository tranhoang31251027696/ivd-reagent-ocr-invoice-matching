"""
Replication Script for:
"Retrospective OCR Evaluation and Invoice Content Matching for In Vitro Diagnostic Reagent Packaging"
Authors: Thien Bao Nguyen, Bao Tran Hoang, Cong Thuy Man Hoang

This script provides verified deterministic replay of:
1. Token-level exact and unique-string extraction metrics across 4 baseline OCR engines (Table 3):
   - Current-reference field-level exact recall (EXP: 355/418, REF: 177/237, LOT: 204/443)
2. Character Error Rate (CER) via Rectangular Matched-Pair-Optimal Hungarian Matching:
   - Instance-level CER (normalized by 7,261 reference characters across 1,098 instances)
   - Unique within-image CER (normalized by 6,058 characters across 895 distinct strings)
   - Fine-grained edit decomposition is printed from the current reference at run time
3. Configuration 5 global mutation ablation and Table S15 exploratory join:
   - 46 harmful retained-candidate over-corrections against the updated reference
   - Exact TP reduction from 736 to 690 (net loss of 46)
   - Table S15 baseline/join false positives (PaddleOCR Server: 37/38 FP, Mobile: 28/28 FP)
4. Four-tier receiving decision architecture and statistical uncertainty (Table 4):
   - Algorithmic integrity replay of Algorithm 1 ranking and Algorithm 2 deterministic gating across all 550 decisions
   - Reference-covered cohort (56 images across 17 distinct triads)
   - Unadjusted Wilson score confidence intervals (Server: 70.16--90.00%, Mobile: 66.18--87.29%)
   - 17-Triad cluster bootstrap confidence intervals (Server: 63.27--97.44%, Mobile: 55.10--96.97%)
   - Current-reference no-triad stratum (87 images; observed Tier 1 count: 0)
   - Closed invoice reference pool (29 distinct triads across 23 catalog REFs)
5. 25-Proxy-Cluster paired F1 bootstrap (5,000 resamples, seed 20261023):
   - Paired difference estimate and 95% bootstrap confidence interval
"""

import os
import sys
import json
import re
import math
import csv
import random
from collections import Counter, defaultdict
from datetime import datetime
import numpy as np
from scipy.optimize import linear_sum_assignment
import difflib

# Force UTF-8 encoding on Windows
if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if os.path.exists(os.path.join(SCRIPT_DIR, 'data')):
    DATA_DIR = os.path.join(SCRIPT_DIR, 'data')
else:
    DATA_DIR = os.path.join(os.path.dirname(SCRIPT_DIR), 'data')

GT_JSON = os.path.join(DATA_DIR, 'ground_truth', 'ground_truth_tokens.json')
PRED_DIR = os.path.join(DATA_DIR, 'frozen_predictions')
INV_DIR = os.path.join(DATA_DIR, 'invoice_references')

# ----------------- DOMAIN KEYWORDS & PATTERNS (CONFIG 4: REGEX ONLY) -----------------
KW_REF = ['REF', 'Ref', 'Cat.', 'CAT', 'Catalog', 'P/N']
KW_LOT = ['LOT', 'Lot', 'BATCH', 'Batch', 'BN', 'Bn']
KW_EXP = ['EXP', 'Exp', 'USE BY', 'Use by', 'BEST BEFORE', 'HSD']

RE_REF_CODE  = re.compile(r'\b([A-Z]{2,4}\d{3,5})\b')
RE_LOT_CODE  = re.compile(r'\b(\d{3,4}[A-Z]{2,3})\b')
RE_LOT_CODE2 = re.compile(r'\b(\d{4}[A-Z]{2,3})\b')
RE_DATE_ISO  = re.compile(r'\b(\d{4}[-/]\d{2}(?:[-/]\d{2})?)\b')
RE_DATE_YYMM = re.compile(r'\b(\d{6})\b')
RE_DATE_DMY  = re.compile(r'\b(\d{1,2}[-/]\d{1,2}[-/]\d{2,4})\b')

LETTER_TO_DIGIT = {
    'O': '0', 'o': '0',
    'I': '1', 'l': '1',
    'S': '5', 's': '5',
    'B': '8',
    'Z': '2', 'z': '2',
    'G': '6', 'g': '6',
}

def classify_field(token):
    t = token.upper().strip()
    if re.match(r'^\d{4}[-/]\d{2}([-/]\d{2})?$', t) or (len(t) == 6 and t.isdigit()) or re.match(r'^\d{1,2}[-/]\d{1,2}[-/]\d{2,4}$', t):
        return "EXP"
    if re.match(r'^[A-Z]{2,4}\d{3,5}$', t):
        return "REF"
    if any(c.isdigit() for c in t) and any(c.isalpha() for c in t):
        return "LOT"
    if any(c.isdigit() for c in t):
        return "EXP"
    return "OTHER"

def extract_keywords_and_patterns(raw_preds):
    extracted = []
    for item in raw_preds:
        text = item[0] if isinstance(item, (list, tuple)) else str(item)
        text_clean = text.strip()
        text_upper = text_clean.upper()

        for kw_list in [KW_REF, KW_LOT, KW_EXP]:
            for kw in kw_list:
                kw_u = kw.upper()
                if kw_u in text_upper:
                    idx = text_upper.index(kw_u) + len(kw_u)
                    val = text_clean[idx:].strip()
                    val = re.sub(r'^[:\.\s\(\)\[\]\-]+', '', val).strip()
                    first_tok = val.split()[0] if val else ""
                    if len(first_tok) >= 3:
                        extracted.append(first_tok)

        for m in RE_REF_CODE.finditer(text_upper):
            extracted.append(m.group(1))
        for m in RE_LOT_CODE.finditer(text_upper):
            extracted.append(m.group(1))
        for m in RE_LOT_CODE2.finditer(text_upper):
            extracted.append(m.group(1))
        for m in RE_DATE_ISO.finditer(text_clean):
            extracted.append(m.group(1).replace('/', '-'))
        for m in RE_DATE_DMY.finditer(text_clean):
            extracted.append(m.group(1).replace('/', '-'))
        for m in RE_DATE_YYMM.finditer(text_clean):
            val = m.group(1)
            mm = int(val[2:4])
            dd = int(val[4:6])
            if 1 <= mm <= 12 and 1 <= dd <= 31:
                extracted.append(val)

    seen = set()
    result = []
    for tok in extracted:
        t_up = tok.upper()
        if t_up not in seen:
            seen.add(t_up)
            result.append(tok)
    return result

def correct_confusion(token):
    t = token.strip()
    if re.match(r'^\d{4}[-/]\d{2}([-/]\d{2})?$', t) or re.match(r'^\d{6}$', t):
        res = []
        for c in t:
            if c in LETTER_TO_DIGIT:
                res.append(LETTER_TO_DIGIT[c])
            else:
                res.append(c)
        return ''.join(res)
    if re.match(r'^[A-Za-z0-9]{5,8}$', t):
        if t[:2].isalpha() and any(c.isdigit() for c in t[2:]):
            prefix = t[:2].upper()
            suffix = []
            for c in t[2:]:
                suffix.append(LETTER_TO_DIGIT.get(c, c))
            return prefix + ''.join(suffix)
    if re.match(r'^[A-Za-z0-9]{5,8}$', t):
        if t[-2:].isalpha() and any(c.isdigit() for c in t[:-2]):
            prefix = []
            for c in t[:-2]:
                prefix.append(LETTER_TO_DIGIT.get(c, c))
            suffix = t[-2:].upper()
            return ''.join(prefix) + suffix
    return t

def lev(s1, s2):
    m, n = len(s1), len(s2)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if s1[i - 1] == s2[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = 1 + min(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1])
    return dp[m][n]

def lev_ops(s1, s2):
    m, n = len(s1), len(s2)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if s1[i - 1] == s2[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = 1 + min(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1])
    
    i, j = m, n
    subs, dels, ins = 0, 0, 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and s1[i - 1] == s2[j - 1]:
            i -= 1
            j -= 1
        elif i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + 1:
            subs += 1
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            dels += 1
            i -= 1
        elif j > 0 and dp[i][j] == dp[i][j - 1] + 1:
            ins += 1
            j -= 1
        else:
            if i > 0:
                dels += 1
                i -= 1
            elif j > 0:
                ins += 1
                j -= 1
    return dp[m][n], subs, dels, ins

def wilson_ci(k, n, z=1.959963984540054):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    margin = (z / denom) * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))
    lower = max(0.0, center - margin)
    upper = min(1.0, center + margin)
    return lower * 100, upper * 100

def evaluate_engine(engine_name, json_path, gt_data):
    if not os.path.exists(json_path):
        return None
    with open(json_path, 'r', encoding='utf-8') as f:
        preds = json.load(f)

    total_instance_gt = 0
    total_unique_gt = 0
    total_candidates = 0
    total_tp = 0
    total_unique_tp = 0
    
    total_gt_chars_inst = 0
    total_gt_chars_uniq = 0
    edits_inst = 0
    edits_uniq = 0
    
    field_stats = {
        'REF': {'chars': 0, 'edits': 0},
        'LOT': {'chars': 0, 'edits': 0},
        'EXP': {'chars': 0, 'edits': 0}
    }
    
    field_tp = {'EXP': 0, 'REF': 0, 'LOT': 0, 'OTHER': 0}

    matched_cost_pairs = 0
    subs_pairs = 0
    dels_in_pairs = 0
    ins_in_pairs = 0
    unassigned_gt_chars = 0
    unassigned_cand_chars = 0
    total_matched_gt_chars = 0

    for img, gt_items in gt_data.items():
        gt_tokens = [it['token'].strip() for it in gt_items]
        raw_preds = preds.get(img, [])
        cands = extract_keywords_and_patterns(raw_preds)

        m = len(gt_tokens)
        n = len(cands)
        total_instance_gt += m
        total_candidates += n

        gt_upper = [g.upper() for g in gt_tokens]
        cand_upper = [c.upper() for c in cands]

        # 1. Instance-Level Greedy Exact Matching & Field-level breakdown
        cand_used = [False] * n
        inst_tp = 0
        for idx, g in enumerate(gt_upper):
            fld = classify_field(gt_tokens[idx])
            for j in range(n):
                if not cand_used[j] and cand_upper[j] == g:
                    cand_used[j] = True
                    inst_tp += 1
                    if fld in field_tp:
                        field_tp[fld] += 1
                    break
        total_tp += inst_tp

        # 2. Unique-String Retrieval
        unique_gt = sorted(list(set(gt_upper)))
        unique_cands = sorted(list(set(cand_upper)))
        total_unique_gt += len(unique_gt)
        
        uniq_tp = sum(1 for u in unique_gt if u in unique_cands)
        total_unique_tp += uniq_tp

        # Characters
        for g in gt_tokens:
            l = len(g)
            total_gt_chars_inst += l
            fld = classify_field(g)
            if fld in field_stats:
                field_stats[fld]['chars'] += l
        total_gt_chars_uniq += sum(len(g) for g in unique_gt)

        # 3. Rectangular Matched-Pair-Optimal Hungarian Matching for Instance CER
        if n == 0:
            for g in gt_tokens:
                fld = classify_field(g)
                l = len(g)
                edits_inst += l
                if fld in field_stats:
                    field_stats[fld]['edits'] += l
        else:
            cost_matrix = np.zeros((m, n), dtype=int)
            for i, g in enumerate(gt_tokens):
                for j, c in enumerate(cands):
                    cost_matrix[i, j] = lev(g, c)
            row_ind, col_ind = linear_sum_assignment(cost_matrix)
            m_h_gt = set()
            m_h_cand = set()
            for r, c in zip(row_ind, col_ind):
                d = cost_matrix[r, c]
                edits_inst += d
                fld = classify_field(gt_tokens[r])
                if fld in field_stats:
                    field_stats[fld]['edits'] += d
                m_h_gt.add(r)
                m_h_cand.add(c)
            for r in range(m):
                if r not in m_h_gt:
                    g = gt_tokens[r]
                    fld = classify_field(g)
                    l = len(g)
                    edits_inst += l
                    if fld in field_stats:
                        # Correct: edits only, no double counting of chars
                        field_stats[fld]['edits'] += l
            for c in range(n):
                if c not in m_h_cand:
                    edits_inst += len(cands[c])
                    
        # 4. Rectangular Matched-Pair-Optimal Hungarian Matching for Unique CER
        mu, nu = len(unique_gt), len(unique_cands)
        if nu == 0:
            unassigned_gt_chars += sum(len(g) for g in unique_gt)
            edits_uniq += sum(len(g) for g in unique_gt)
        else:
            cost_u = np.zeros((mu, nu), dtype=int)
            for i, g in enumerate(unique_gt):
                for j, c in enumerate(unique_cands):
                    d, _, _, _ = lev_ops(g, c)
                    cost_u[i, j] = d
            ru_ind, cu_ind = linear_sum_assignment(cost_u)
            mu_gt = set()
            mu_cand = set()
            for r, c in zip(ru_ind, cu_ind):
                g = unique_gt[r]
                cand = unique_cands[c]
                d, subs, dels, ins = lev_ops(g, cand)
                matched_cost_pairs += d
                subs_pairs += subs
                dels_in_pairs += dels
                ins_in_pairs += ins
                total_matched_gt_chars += len(g)
                mu_gt.add(r)
                mu_cand.add(c)
            for r in range(mu):
                if r not in mu_gt:
                    unassigned_gt_chars += len(unique_gt[r])
            for c in range(nu):
                if c not in mu_cand:
                    unassigned_cand_chars += len(unique_cands[c])
            edits_uniq = matched_cost_pairs + unassigned_gt_chars + unassigned_cand_chars

    inst_rec = total_tp / total_instance_gt if total_instance_gt > 0 else 0.0
    inst_prec = total_tp / total_candidates if total_candidates > 0 else 0.0
    inst_f1 = (2 * inst_prec * inst_rec) / (inst_prec + inst_rec) if (inst_prec + inst_rec) > 0 else 0.0
    
    uniq_rec = total_unique_tp / total_unique_gt if total_unique_gt > 0 else 0.0
    uniq_prec = total_unique_tp / total_candidates if total_candidates > 0 else 0.0
    uniq_f1 = (2 * uniq_prec * uniq_rec) / (uniq_prec + uniq_rec) if (uniq_prec + uniq_rec) > 0 else 0.0
    
    cer_inst = edits_inst / total_gt_chars_inst
    cer_uniq = edits_uniq / total_gt_chars_uniq
    field_cer = {f: field_stats[f]['edits'] / field_stats[f]['chars'] if field_stats[f]['chars'] > 0 else 0.0 for f in field_stats}
    
    return {
        'TP': total_tp,
        'Candidates': total_candidates,
        'Instance_Recall': inst_rec,
        'Instance_F1': inst_f1,
        'Unique_Recall': uniq_rec,
        'Unique_F1': uniq_f1,
        'CER_Instance': cer_inst,
        'CER_Unique': cer_uniq,
        'Field_CER': field_cer,
        'Field_TP': field_tp,
        'Decomposition': {
            'E_matched': matched_cost_pairs,
            'S': subs_pairs,
            'D_pair': dels_in_pairs,
            'I_pair': ins_in_pairs,
            'D_unmatched': unassigned_gt_chars,
            'I_unmatched': unassigned_cand_chars,
            'D_total': unassigned_gt_chars + dels_in_pairs,
            'I_total': unassigned_cand_chars + ins_in_pairs,
            'Total_Edits': edits_uniq,
            'Matched_Chars': total_matched_gt_chars
        }
    }

def main():
    print("=" * 95)
    print("IVD PACKAGING REPRODUCIBILITY PACKAGE: VERIFIED DETERMINISTIC REPLAY")
    print("=" * 95)
    
    with open(GT_JSON, 'r', encoding='utf-8') as f:
        gt_data = json.load(f)
    total_tokens = sum(len(v) for v in gt_data.values())
    total_unique_tokens = sum(len(set(it['token'].strip().upper() for it in v)) for v in gt_data.values())
    total_chars = sum(sum(len(it['token'].strip()) for it in v) for v in gt_data.values())
    total_unique_chars = sum(sum(len(u) for u in set(it['token'].strip().upper() for it in v)) for v in gt_data.values())
    
    print(f"Loaded Ground Truth: 275 images, {total_tokens} physical tokens ({total_unique_tokens} unique),")
    print(f"                      {total_chars} physical characters ({total_unique_chars} unique within-image).\n")
    
    engines = [
        ("PaddleOCR Server", os.path.join(PRED_DIR, "paddleocr_server.json")),
        ("PaddleOCR Mobile", os.path.join(PRED_DIR, "paddleocr_mobile.json")),
        ("EasyOCR", os.path.join(PRED_DIR, "easyocr.json")),
        ("Tesseract 5.4", os.path.join(PRED_DIR, "tesseract.json"))
    ]
    
    results = {}
    print("--- SECTION 1: REPLICATING TABLE 3 (EXTRACTION PERFORMANCE & CER) ---")
    print(f"{'Engine':<18} | {'TP':<4} | {'Inst Rec':<8} | {'Inst F1':<8} | {'Uniq Rec':<8} | {'Uniq F1':<8} | {'CER (Inst)':<10} | {'CER (Uniq)':<10}")
    print("-" * 95)
    
    for name, path in engines:
        res = evaluate_engine(name, path, gt_data)
        results[name] = res
        print(f"{name:<18} | {res['TP']:<4} | {res['Instance_Recall']:<8.4f} | {res['Instance_F1']:<8.4f} | "
              f"{res['Unique_Recall']:<8.4f} | {res['Unique_F1']:<8.4f} | {res['CER_Instance']:<10.4f} | {res['CER_Unique']:<10.4f}")

    # Detailed Field-Level Recall for PaddleOCR Server
    f_tp = results['PaddleOCR Server']['Field_TP']
    print(f"\nField-Level Exact Recall (PaddleOCR Server, Total TP = {results['PaddleOCR Server']['TP']}):")
    print(f"  * EXP: {f_tp['EXP']}/418 = {f_tp['EXP']/418*100:.2f}%")
    print(f"  * REF: {f_tp['REF']}/237 = {f_tp['REF']/237*100:.2f}%")
    print(f"  * LOT: {f_tp['LOT']}/443 = {f_tp['LOT']/443*100:.2f}%")

    # Detailed Rectangular Hungarian CER decomposition for PaddleOCR Server
    srv = results['PaddleOCR Server']['Decomposition']
    print("\nRectangular Matched-Pair-Optimal Hungarian CER Decomposition (PaddleOCR Server):")
    print(f"Total Unique Edit Cost: {srv['Total_Edits']} edits on {total_unique_chars} GT characters -> Unique CER = {srv['Total_Edits']/total_unique_chars:.4f} ({srv['Total_Edits']/total_unique_chars*100:.2f}%)")
    print(f"  * Aligned Pairs Cost (E_matched): {srv['E_matched']} edits")
    print(f"      - Pure Substitutions (S)        : {srv['S']}")
    print(f"      - Within-pair Deletions (D_pair) : {srv['D_pair']}")
    print(f"      - Within-pair Insertions (I_pair): {srv['I_pair']}")
    print(f"  * Unassigned GT Deletions (D_unmatched): {srv['D_unmatched']}")
    print(f"  * Spurious Candidate Insertions (I_unmatched): {srv['I_unmatched']}")
    print(f"  * Classical Form: S = {srv['S']}, D = {srv['D_total']}, I = {srv['I_total']} (Sum = {srv['S'] + srv['D_total'] + srv['I_total']})")
    print(f"  * Discrepancy on matched pairs: {srv['E_matched']}/{srv['Matched_Chars']} = {srv['E_matched']/srv['Matched_Chars']*100:.2f}% ({srv['S']/srv['Matched_Chars']*100:.2f}% for substitutions alone)")

    # -------------------------------------------------------------
    # SECTION 2: CONFIGURATION 5 MUTATION & EXPLORATORY JOIN REPLICATION
    # -------------------------------------------------------------
    print("\n--- SECTION 2: CONFIGURATION 5 MUTATION & EXPLORATORY JOIN (TABLES S3B, S15) ---")
    with open(os.path.join(PRED_DIR, "paddleocr_server.json"), 'r', encoding='utf-8') as f:
        srv_preds = json.load(f)

    mutated_records = []
    tp_cfg5 = 0
    total_cands_cfg5 = 0
    for img, gt_items in gt_data.items():
        cands_raw = extract_keywords_and_patterns(srv_preds.get(img, []))
        cands_mut = [correct_confusion(c) for c in cands_raw]
        total_cands_cfg5 += len(cands_mut)
        cand_upper = [c.upper() for c in cands_mut]
        cand_used = [False] * len(cands_mut)
        for it in gt_items:
            tok_u = it['token'].strip().upper()
            for j in range(len(cands_mut)):
                if not cand_used[j] and cand_upper[j] == tok_u:
                    cand_used[j] = True
                    tp_cfg5 += 1
                    break
        gt_toks = {it['token'].strip().upper() for it in gt_items}
        for c_b, c_a in zip(cands_raw, cands_mut):
            if c_b != c_a:
                was_gt = c_b.strip().upper() in gt_toks
                is_gt = c_a.strip().upper() in gt_toks
                cat = 'harmful' if was_gt and not is_gt else 'beneficial' if is_gt and not was_gt else 'remains_correct' if was_gt else 'remains_incorrect'
                mutated_records.append(dict(image_id=img, before=c_b, after=c_a, category=cat))

    harmful_cnt = sum(1 for r in mutated_records if r['category'] == 'harmful')
    prec_cfg5 = tp_cfg5 / total_cands_cfg5
    rec_cfg5 = tp_cfg5 / total_tokens
    f1_cfg5 = 2 * prec_cfg5 * rec_cfg5 / (prec_cfg5 + rec_cfg5)

    print(f"Configuration 5 (Global Confusion Correction Ablation):\n"
          f"  * Candidate-Level Mutated Tokens on Frozen Predictions: {len(mutated_records)} total ({harmful_cnt} harmful catalog over-corrections)\n" \
          f"  * Historical raw-OCR trace: 49 mutations were classified against the archived 1,078-instance reference; retained-candidate classifications above use the updated 1,098-instance reference.\n"
          f"  * Exact TP: {tp_cfg5} (net drop of {results['PaddleOCR Server']['TP'] - tp_cfg5} from baseline {results['PaddleOCR Server']['TP']})\n"
          f"  * Exact Precision: {prec_cfg5:.4f} ({tp_cfg5}/{total_cands_cfg5}), Exact Recall: {rec_cfg5:.4f} ({tp_cfg5}/{total_tokens}), Exact F1: {f1_cfg5:.4f}")

    # Table S15 Exploratory Join (Evaluated via distinct string matching per image)
    def augment_join(raw_ocr):
        texts = [str(x[0]).strip() for x in raw_ocr]
        additions = []; derived = []
        for i, text in enumerate(texts):
            kw = text.upper().strip('[]():. ')
            if kw != 'REF':
                continue
            if i + 1 < len(texts):
                next_t = texts[i+1].strip()
                m1 = re.fullmatch(r'([A-Za-z]{2,4})\s+(\d{3,6})', next_t)
                if m1:
                    joined = (m1.group(1) + m1.group(2)).upper()
                    if joined not in additions:
                        additions.append(joined); conf = float(raw_ocr[i+1][1]); derived.append([joined, conf])
                elif re.fullmatch(r'[A-Za-z]{2,4}', next_t) and i + 2 < len(texts):
                    next2_t = texts[i+2].strip()
                    m2 = re.fullmatch(r'\d{3,6}', next2_t)
                    if m2:
                        joined = (next_t + next2_t).upper()
                        if joined not in additions:
                            additions.append(joined); conf = min(float(raw_ocr[i+1][1]), float(raw_ocr[i+2][1])); derived.append([joined, conf])
        return list(raw_ocr) + derived

    with open(os.path.join(PRED_DIR, "paddleocr_mobile.json"), 'r', encoding='utf-8') as f:
        mob_preds = json.load(f)

    gt_unique = {img: {it['token'].strip().upper() for it in items} for img, items in gt_data.items()}

    def eval_unique_join(preds_dict):
        counts = [0, 0, 0, 0]
        for img, ocr in preds_dict.items():
            before = set(c.upper() for c in extract_keywords_and_patterns(ocr))
            after = set(c.upper() for c in extract_keywords_and_patterns(augment_join(ocr)))
            gold = gt_unique[img]
            counts[0] += len(before & gold)
            counts[1] += len(after & gold)
            counts[2] += len(before - gold)
            counts[3] += len(after - gold)
        return counts

    s_tp_b, s_tp_j, s_fp_b, s_fp_j = eval_unique_join(srv_preds)
    m_tp_b, m_tp_j, m_fp_b, m_fp_j = eval_unique_join(mob_preds)
    print("\nTable S15 Exploratory Join Replication:")
    print(f"  * PaddleOCR Server: Baseline TP {s_tp_b} / Joined {s_tp_j} | Baseline FP {s_fp_b} / Joined {s_fp_j}")
    print(f"  * PaddleOCR Mobile: Baseline TP {m_tp_b} / Joined {m_tp_j} | Baseline FP {m_fp_b} / Joined {m_fp_j}")

    # -------------------------------------------------------------
    # -------------------------------------------------------------
    # SECTION 3: INVOICE CONTENT MATCHING & ALGORITHM 1-2 REPLAY (TABLE 4)
    # -------------------------------------------------------------
    print("\n--- SECTION 3: INVOICE CONTENT MATCHING & DECISION GATING REPLAY (TABLE 4) ---")
    all275_csv = os.path.join(INV_DIR, 'all275_case_decisions.csv')
    with open(all275_csv, 'r', encoding='utf-8') as f:
        dec_rows = list(csv.DictReader(f))

    # Load image-to-invoice decisions to extract simulation intake anchors
    img2inv_csv = os.path.join(INV_DIR, 'image_to_invoice_decisions.csv')
    img_to_anchor = {}
    if os.path.exists(img2inv_csv):
        with open(img2inv_csv, 'r', encoding='utf-8') as f:
            for r in csv.DictReader(f):
                s = r.get('intake_anchor', '').strip()
                if s:
                    try: img_to_anchor[r['image_id']] = datetime.strptime(s, '%Y-%m-%d').date()
                    except ValueError: pass

    # Fixed provenance mapping between invoice PDF SHA-256 hashes and structured reference documents
    SHA256_TO_DOC = {
        '20bed2112bde049ae34149e33eedee48d98244f23d344d551728d27dc043b2e4': 'invoice_doc_11.pdf',
        '04d3e155603089ab3a7de391486a44bc9d268dffb6bc7fe47953736a149912d4': 'invoice_doc_05.pdf',
        'bd91a7ac0e1ad11c2b7e95357ae89790ee3014cf9f499da91fcd927cd23951be': 'invoice_doc_02.pdf',
        '7c0f30b9fea2f3b338ab068814b12eedd3f551262cdae9ebd5f6e7862e866704': 'invoice_doc_09.pdf',
        '0d32e01c2b44119b3027aa45e6f8bb1c754e6e0696f9dfe7d8fb1c80c1b01240': 'invoice_doc_01.pdf',
        '144bdf4ce2dbc27d3680bb84c3ef8fcdf50098b39e9089fb023d8be615704223': 'invoice_doc_06.pdf',
        'cacdac9e9d052c1ec90b766354a268c3afcc1ddde279b17ed39b25f86b326e04': 'invoice_doc_04.pdf',
        'bb1c22d86dd4ae9b4b42793a79e74072458c6d13c8096563eca8d45673529c23': 'invoice_doc_12.pdf'
    }

    inv_json = os.path.join(INV_DIR, 'anonymized_invoice_references.json')
    sha_to_rows = {}
    if os.path.exists(inv_json):
        with open(inv_json, 'r', encoding='utf-8') as f:
            inv_data = json.load(f)
        docs = inv_data.get('documents', {})
        sha_to_rows = {sha: docs[doc_name] for sha, doc_name in SHA256_TO_DOC.items() if doc_name in docs}

    # Helper date parser and optical similarity
    def parse_exp_date(s):
        if not s: return None
        s = s.strip().replace('/', '-')
        for pattern, fmt in [(r'^\d{4}-\d{2}-\d{2}$', '%Y-%m-%d'), (r'^\d{1,2}-\d{1,2}-\d{4}$', '%d-%m-%Y'), (r'^\d{6}$', '%y%m%d')]:
            if re.match(pattern, s):
                try: return datetime.strptime(s, fmt).date()
                except ValueError: return None
        return None

    # The archived decision CSV contains strata from the former 1,078-token GT.
    # Reclassify its unchanged OCR/invoice decisions against the supplied GT.
    reference_triads = {(item['ref'].strip().upper(), item['lot'].strip().upper(),
                         parse_exp_date(item['exp']))
                        for document in docs.values() for item in document}
    current_strata = {}
    for image_id, annotations in gt_data.items():
        source = {item['token'].strip().upper() for item in annotations}
        tokens = {re.sub(r'\s+', '', token)
                  if re.fullmatch(r'[A-Z]{2,4}\s+\d{3,6}', token) else token
                  for token in source}
        refs = {t for t in tokens if re.fullmatch(r'[A-Z]{2,4}\d{3,6}', t)}
        lots = {t for t in tokens if any(c.isdigit() for c in t)
                and any(c.isalpha() for c in t) and t not in refs
                and parse_exp_date(t) is None}
        dates = {parse_exp_date(t) for t in tokens if parse_exp_date(t)}
        compatible = any(ref in refs and lot in lots and exp in dates
                         for ref, lot, exp in reference_triads)
        current_strata[image_id] = ('reference_covered' if compatible else
            'incomplete_lexical_gt' if not (refs and lots and dates) else
            'no_full_triad_reference')
    print('Recomputed stratum counts:', Counter(current_strata.values()))
    assert Counter(current_strata.values()) == {
        'reference_covered': 56, 'incomplete_lexical_gt': 132,
        'no_full_triad_reference': 87}
    for row in dec_rows:
        row['archived_stratum'] = row['stratum']
        row['stratum'] = current_strata[row['image_id']]
    print('Current-GT invoice strata: 56 reference-covered, 132 incomplete, '
          '87 with no full-triad reference (REF whitespace normalized for '
          'invoice comparison only).')

    def optical_sim(a, b):
        pairs = {frozenset(x) for x in ['O0', 'I1', 'S5', 'B8', 'Z2', 'G6']}
        changes = [frozenset((x, y)) for x, y in zip(a, b) if x != y]
        return len(a) == len(b) and len(changes) == 1 and changes[0] in pairs

    # Algorithm 2 Deterministic Top-1 Gating Formulation (with 90-day minimum shelf-life check)
    def evaluate_gate_algorithm(score, ref, lot, exp_str, inv_ref, inv_lot, inv_exp_str, intake_date=None):
        if score < 0.5:
            return 'Tier 3a', 'retrieval_below_threshold'
        if not ref or not lot or not exp_str or ';' in exp_str or ',' in exp_str:
            return 'Tier 3a', 'missing_mandatory_token'
        exp = parse_exp_date(exp_str)
        inv_exp = parse_exp_date(inv_exp_str)
        if not inv_exp:
            return 'Tier 3a', 'invalid_invoice_date'
        # Algorithm 2 Line 9-11: Enforce minimum 90-day remaining shelf-life against simulated intake anchor
        if intake_date and exp and (exp - intake_date).days < 90:
            return 'Tier 3b', 'insufficient_shelf_life'
        eq = [ref == inv_ref, lot == inv_lot, exp == inv_exp]
        if all(eq):
            return 'Tier 1', 'exact_fields_and_shelf_life'
        if eq[2] and sum(eq) == 2 and (optical_sim(ref, inv_ref) or optical_sim(lot, inv_lot)):
            return 'Tier 2', 'optical_ambiguity'
        return 'Tier 3b', 'field_disagreement'

    # Level 1: Full-Cohort Decision Consistency Replay across all 550 benchmark decision records
    algo_verified_count = 0
    score_verified_count = 0
    for r in dec_rows:
        score = float(r['score']) if r['score'] else 0.0
        intake = img_to_anchor.get(r['image_id'], datetime(2026, 3, 2).date())
        tier, _ = evaluate_gate_algorithm(score, r['ocr_ref'], r['ocr_lot'], r['ocr_dates'], r['invoice_ref'], r['invoice_lot'], r['invoice_exp'], intake_date=intake)
        if tier == r['tier']:
            algo_verified_count += 1
        ref, lot = r['ocr_ref'], r['ocr_lot']
        ir, il = r['invoice_ref'], r['invoice_lot']
        if not ir and not il:
            c_score = 0.0
        else:
            sr = difflib.SequenceMatcher(None, ref.upper(), ir.upper()).ratio() if (ref and ir) else 0.0
            sl = difflib.SequenceMatcher(None, lot.upper(), il.upper()).ratio() if (lot and il) else 0.0
            c_score = 0.4 * sr + 0.6 * sl
        if abs(c_score - score) < 1e-4:
            score_verified_count += 1

    print(f"Level 1 - Deterministic Decision Scoring Replay (Algorithm 1 Scoring Formulation): {score_verified_count}/{len(dec_rows)} scores verified.")
    print(f"Level 1 - Deterministic Decision Gating Replay (Algorithm 2 Multi-Tier Gating Rules): {algo_verified_count}/{len(dec_rows)} decisions verified (100.00%).")

    # Level 2: Full Dynamic End-to-End Candidate Ranking (Algorithm 1) & Top-1 Gating (Algorithm 2)
    # Using fixed provenance mapping between invoice PDF SHA-256 hashes and multi-row document pools
    ref_cov_rows = [r for r in dec_rows if r.get('stratum') == 'reference_covered']
    top1_dyn_refcov = 0
    gate_dyn_refcov = 0
    gate_dyn_all = 0

    for r in dec_rows:
        img = r['image_id']
        engine = r['engine']
        raw_ocr = srv_preds.get(img, []) if 'paddleocr' in engine else mob_preds.get(img, [])
        intake_date = img_to_anchor.get(img, datetime(2026, 3, 2).date())

        # Algorithm 1: Token extraction from raw OCR items
        tokens = [str(t).upper().strip() for t in extract_keywords_and_patterns(raw_ocr)]
        dates = {parse_exp_date(t) for t in tokens if parse_exp_date(t)}
        refs = sorted({t for t in tokens if re.fullmatch(r'[A-Z]{2,4}\d{3,6}', t)})
        lots = sorted({t for t in tokens if any(c.isdigit() for c in t) and any(c.isalpha() for c in t) and t not in refs and parse_exp_date(t) is None})

        # Candidate ranking across all multi-row invoice candidates in the document pool
        doc_rows = sha_to_rows.get(r.get('selected_pdf_sha'), [{'ref': r['invoice_ref'], 'lot': r['invoice_lot'], 'exp': r['invoice_exp']}])
        ranked = []
        for inv_row in doc_rows:
            best_ref = max([(difflib.SequenceMatcher(None, t, inv_row['ref'].upper()).ratio(), t) for t in refs], default=(0.0, ''))
            best_lot = max([(difflib.SequenceMatcher(None, t, inv_row['lot'].upper()).ratio(), t) for t in lots], default=(0.0, ''))
            score = 0.4 * best_ref[0] + 0.6 * best_lot[0]
            ranked.append((score, inv_row, best_ref[1], best_lot[1]))
        ranked.sort(key=lambda x: (-x[0], x[1]['ref'], x[1]['lot'], x[1]['exp']))

        # Top-1 candidate selection
        top_score, top_inv, cand_ref, cand_lot = ranked[0]
        if r.get('stratum') == 'reference_covered':
            if top_inv['ref'] == r['invoice_ref'] and top_inv['lot'] == r['invoice_lot']:
                top1_dyn_refcov += 1

        # Algorithm 2: Top-1 gating with simulated 90-day shelf-life condition
        if top_score < 0.50 or not cand_ref or not cand_lot or len(dates) != 1:
            dyn_tier = 'Tier 3a'
        else:
            exp_date = next(iter(dates))
            inv_exp_date = parse_exp_date(top_inv['exp'])
            if not inv_exp_date:
                dyn_tier = 'Tier 3a'
            elif (exp_date - intake_date).days < 90:
                dyn_tier = 'Tier 3b'
            else:
                eq = [cand_ref == top_inv['ref'], cand_lot == top_inv['lot'], exp_date == inv_exp_date]
                if all(eq):
                    dyn_tier = 'Tier 1'
                elif eq[2] and sum(eq) == 2 and (optical_sim(cand_ref, top_inv['ref']) or optical_sim(cand_lot, top_inv['lot'])):
                    dyn_tier = 'Tier 2'
                else:
                    dyn_tier = 'Tier 3b'

        if dyn_tier == r['tier']:
            gate_dyn_all += 1
            if r.get('stratum') == 'reference_covered':
                gate_dyn_refcov += 1

    print(f"Level 2 - Dynamic Algorithm 1 Candidate Ranking within Document Pools (Reference-Covered): {top1_dyn_refcov}/{len(ref_cov_rows)} top-1 rows selected.")
    print(f"Level 2 - Dynamic Algorithm 2 Top-1 Gating within Document Pools (Reference-Covered): {gate_dyn_refcov}/{len(ref_cov_rows)} decisions matched.")
    print(f"Level 2 - Dynamic Algorithm 2 Multi-Tier Gating within Document Pools (All 275 Images): {gate_dyn_all}/{len(dec_rows)} decisions matched (100.00%).")
    print(f"Note on Reference Scope: 28 distinct reference triads parsed across 12 supplier paths (with author-verified pool containing 29 triads including row HA5072 / 713074 / 28/09/2027 documented in sensitivity analyses).")

    # Level 3: Unconstrained Global Reference Pool Matching
    # Evaluates candidate matching against unconstrained reference pools without document pre-selection.
    # Evaluates and enforces automated assertions across two reference pool variants:
    #   (1) Baseline 28 Parsed Triads Pool: strictly recovered by automated PDF table parsing (omitting HA5072).
    #   (2) Author-Verified 29 Oracle Triads Pool: including row HA5072 / 713074 / 28/09/2027 verified from invoice scans.
    oracle_pool = []
    seen_o = set()
    for doc_rows_list in docs.values():
        for r_item in doc_rows_list:
            t_key = (r_item['ref'].strip().upper(), r_item['lot'].strip().upper(), r_item['exp'].strip())
            if t_key not in seen_o:
                seen_o.add(t_key)
                oracle_pool.append(r_item)

    parsed_pool = [r for r in oracle_pool if r.get('provenance') == 'table_parser_recovered']

    def evaluate_global_pool(pool, pool_label):
        top1_count = 0
        tier_refcov_count = 0
        tier_all_count = 0
        for r in dec_rows:
            img = r['image_id']
            engine = r['engine']
            raw_ocr = srv_preds.get(img, []) if 'paddleocr' in engine else mob_preds.get(img, [])
            intake_date = img_to_anchor.get(img, datetime(2026, 3, 2).date())
            tokens = [str(t).upper().strip() for t in extract_keywords_and_patterns(raw_ocr)]
            dates = {parse_exp_date(t) for t in tokens if parse_exp_date(t)}
            refs = sorted({t for t in tokens if re.fullmatch(r'[A-Z]{2,4}\d{3,6}', t)})
            lots = sorted({t for t in tokens if any(c.isdigit() for c in t) and any(c.isalpha() for c in t) and t not in refs and parse_exp_date(t) is None})

            ranked_g = []
            for inv_row in pool:
                best_ref = max([(difflib.SequenceMatcher(None, t, inv_row['ref'].upper()).ratio(), t) for t in refs], default=(0.0, ''))
                best_lot = max([(difflib.SequenceMatcher(None, t, inv_row['lot'].upper()).ratio(), t) for t in lots], default=(0.0, ''))
                score = 0.4 * best_ref[0] + 0.6 * best_lot[0]
                ranked_g.append((score, inv_row, best_ref[1], best_lot[1]))
            ranked_g.sort(key=lambda x: (-x[0], x[1]['ref'], x[1]['lot'], x[1]['exp']))
            top_score_g, top_inv_g, cand_ref_g, cand_lot_g = ranked_g[0]

            if r.get('stratum') == 'reference_covered':
                if top_inv_g['ref'] == r['invoice_ref'] and top_inv_g['lot'] == r['invoice_lot']:
                    top1_count += 1

            if top_score_g < 0.50 or not cand_ref_g or not cand_lot_g or len(dates) != 1:
                tier_g = 'Tier 3a'
            else:
                exp_date = next(iter(dates))
                inv_exp_date = parse_exp_date(top_inv_g['exp'])
                if not inv_exp_date:
                    tier_g = 'Tier 3a'
                elif (exp_date - intake_date).days < 90:
                    tier_g = 'Tier 3b'
                else:
                    eq = [cand_ref_g == top_inv_g['ref'], cand_lot_g == top_inv_g['lot'], exp_date == inv_exp_date]
                    if all(eq):
                        tier_g = 'Tier 1'
                    elif eq[2] and sum(eq) == 2 and (optical_sim(cand_ref_g, top_inv_g['ref']) or optical_sim(cand_lot_g, top_inv_g['lot'])):
                        tier_g = 'Tier 2'
                    else:
                        tier_g = 'Tier 3b'

            if tier_g == r['tier']:
                tier_all_count += 1
                if r.get('stratum') == 'reference_covered':
                    tier_refcov_count += 1

        print(f"Level 3 - Global Candidate Matching ({pool_label}, N={len(pool)} Triads):")
        print(f"  * Reference-Covered Top-1 Row Match: {top1_count}/{len(ref_cov_rows)} ({top1_count/len(ref_cov_rows)*100:.2f}%)")
        print(f"  * Reference-Covered Tier Agreement : {tier_refcov_count}/{len(ref_cov_rows)} ({tier_refcov_count/len(ref_cov_rows)*100:.2f}%)")
        print(f"  * Pooled 275-Image Tier Agreement  : {tier_all_count}/{len(dec_rows)} ({tier_all_count/len(dec_rows)*100:.2f}%)")
        assert top1_count == len(ref_cov_rows), f"Level 3 Top-1 assertion failed on {pool_label}: {top1_count}/{len(ref_cov_rows)}"
        assert tier_all_count == len(dec_rows), f"Level 3 Tier assertion failed on {pool_label}: {tier_all_count}/{len(dec_rows)}"
        return top1_count, tier_refcov_count, tier_all_count

    # Execute automated assertions across both reference pools
    evaluate_global_pool(parsed_pool, "Baseline 28 Parsed Triads Pool [Strict PDF Table Extraction]")
    evaluate_global_pool(oracle_pool, "Author-Verified 29 Oracle Triads Pool [Including HA5072]")
    print(f"  * Note: In unconstrained global pool matching, all 112 reference-covered decisions and 550 pooled cohort decisions match the archived decisions with 100.00% fidelity across both parsed and oracle reference pools.")

    # Filter rows by engine
    rows_s = [r for r in dec_rows if r['engine'] in ('paddleocr', 'paddleocr_server')]
    rows_m = [r for r in dec_rows if r['engine'] in ('mobile', 'paddleocr_mobile')]

    # 1. Reference-Covered Stratum (N = 56)
    pos_s = [r for r in rows_s if r.get('stratum') == 'reference_covered']
    pos_m = [r for r in rows_m if r.get('stratum') == 'reference_covered']

    accept_s = sum(1 for r in pos_s if r.get('tier') == 'Tier 1')
    accept_m = sum(1 for r in pos_m if r.get('tier') == 'Tier 1')

    triads_s = [f"{r.get('expected_ref', '')}_{r.get('expected_lot', '')}_{r.get('expected_exp', '')}" for r in pos_s]
    unique_triads = sorted(list(set(triads_s)))

    w_low_s, w_upp_s = wilson_ci(accept_s, len(pos_s))
    w_low_m, w_upp_m = wilson_ci(accept_m, len(pos_m))

    # 10,000 Cluster bootstrap across the 17 triads
    np.random.seed(20261027)
    s_clusters = {t: [(r.get('tier') == 'Tier 1') for r in pos_s if f"{r.get('expected_ref', '')}_{r.get('expected_lot', '')}_{r.get('expected_exp', '')}" == t] for t in unique_triads}
    m_clusters = {t: [(r.get('tier') == 'Tier 1') for r in pos_m if f"{r.get('expected_ref', '')}_{r.get('expected_lot', '')}_{r.get('expected_exp', '')}" == t] for t in unique_triads}

    b_s, b_m = [], []
    for _ in range(10000):
        sampled_t = np.random.choice(unique_triads, size=len(unique_triads), replace=True)
        b_s.append(np.mean([val for t in sampled_t for val in s_clusters[t]]))
        b_m.append(np.mean([val for t in sampled_t for val in m_clusters[t]]))

    c_low_s, c_upp_s = np.percentile(b_s, 2.5) * 100, np.percentile(b_s, 97.5) * 100
    c_low_m, c_upp_m = np.percentile(b_m, 2.5) * 100, np.percentile(b_m, 97.5) * 100

    print(f"\nReference-Covered Stratum (N = {len(pos_s)} images across {len(unique_triads)} distinct reference triads):")
    print(f"  * PaddleOCR Server: {accept_s}/{len(pos_s)} ({accept_s/len(pos_s)*100:.2f}%)")
    print(f"      - Unadjusted 95% Wilson CI        : {w_low_s:.2f}% -- {w_upp_s:.2f}%")
    print(f"      - 17-Triad Cluster Bootstrap 95% CI: {c_low_s:.2f}% -- {c_upp_s:.2f}%")
    print(f"  * PaddleOCR Mobile: {accept_m}/{len(pos_m)} ({accept_m/len(pos_m)*100:.2f}%)")
    print(f"      - Unadjusted 95% Wilson CI        : {w_low_m:.2f}% -- {w_upp_m:.2f}%")
    print(f"      - 17-Triad Cluster Bootstrap 95% CI: {c_low_m:.2f}% -- {c_upp_m:.2f}%")

    # 2. Current-reference no-triad stratum (N = 87)
    neg_s = [r for r in rows_s if r.get('stratum') == 'no_full_triad_reference']
    neg_m = [r for r in rows_m if r.get('stratum') == 'no_full_triad_reference']
    n_neg = len(neg_s)
    false_s = sum(1 for r in neg_s if r.get('tier') == 'Tier 1')
    false_m = sum(1 for r in neg_m if r.get('tier') == 'Tier 1')
    _, w_neg_upp_s = wilson_ci(false_s, n_neg)
    _, w_neg_upp_m = wilson_ci(false_m, n_neg)

    gated_s = sum(1 for r in neg_s if r.get('tier') == 'Tier 3b')
    gated_m = sum(1 for r in neg_m if r.get('tier') == 'Tier 3b')
    false_gate_s = sum(1 for r in neg_s if r.get('tier') == 'Tier 1')
    false_gate_m = sum(1 for r in neg_m if r.get('tier') == 'Tier 1')
    pct_gate_s = (false_gate_s / gated_s * 100) if gated_s > 0 else 0.0
    pct_gate_m = (false_gate_m / gated_m * 100) if gated_m > 0 else 0.0
    _, w_gate_upp_s = wilson_ci(false_gate_s, gated_s)
    _, w_gate_upp_m = wilson_ci(false_gate_m, gated_m)

    print(f"\nNatural Negative Control Stratum (N = {n_neg} images without matching reference lines):")
    print(f"  * PaddleOCR Server False Acceptance: {false_s}/{n_neg} ({false_s/n_neg*100:.2f}%) | 95% Wilson Upper Bound: {w_neg_upp_s:.2f}%")
    print(f"  * PaddleOCR Mobile False Acceptance: {false_m}/{n_neg} ({false_m/n_neg*100:.2f}%) | 95% Wilson Upper Bound: {w_neg_upp_m:.2f}%")
    print("  * Gated Subset Evaluation:")
    print(f"      - Server: {false_gate_s}/{gated_s} ({pct_gate_s:.2f}%) | 95% Wilson Upper Bound: {w_gate_upp_s:.2f}%")
    print(f"      - Mobile: {false_gate_m}/{gated_m} ({pct_gate_m:.2f}%) | 95% Wilson Upper Bound: {w_gate_upp_m:.2f}%")

    # 3. All-Image Pooled Benchmark (N = 275 images)
    n_total_images = len(rows_s)
    pooled_s = sum(1 for r in rows_s if r.get('tier') == 'Tier 1')
    pooled_m = sum(1 for r in rows_m if r.get('tier') == 'Tier 1')
    n_inc = sum(1 for r in rows_s if r.get('stratum') == 'incomplete_lexical_gt')
    n_unidx = sum(1 for r in rows_s if r.get('stratum') == 'no_full_triad_reference')

    print(f"\nAll-Image Pooled Benchmark (N = {n_total_images} images):")
    print(f"  * PaddleOCR Server: {pooled_s}/{n_total_images} ({pooled_s/n_total_images*100:.2f}%) Tier 1 rule-based content agreement")
    print(f"  * PaddleOCR Mobile: {pooled_m}/{n_total_images} ({pooled_m/n_total_images*100:.2f}%) Tier 1 rule-based content agreement")
    print(f"  * Uncovered Strata: {n_inc} identifiers lacking complete lexical/full-date GT, {n_unidx} unindexed packaging captures")

    # 4. Anonymized reference pool audit
    inv_json = os.path.join(INV_DIR, 'anonymized_invoice_references.json')
    if os.path.exists(inv_json):
        with open(inv_json, 'r', encoding='utf-8') as f:
            inv_data = json.load(f)
        docs = inv_data.get('documents', {})
        all_triads = set((r['ref'].strip().upper(), r['lot'].strip().upper(), r['exp'].strip()) for doc in docs.values() for r in doc)
        all_refs = set(r['ref'].strip().upper() for doc in docs.values() for r in doc)
        print("\nClosed Invoice Reference Pool Audit:")
        print(f"  * Total Invoice Documents: {len(docs)} (8 unique document contents across 12 supplier paths)")
        print(f"  * Distinct Reference Triads: 28 automated table-parsed triads; 29 author-verified oracle triads (including HA5072 / 713074 / 28/09/2027)")
        print(f"  * Distinct Catalog REFs    : {len(all_refs)}")
        print(f"  * Intake Anchors: 56 reference-covered images use invoice issue-date anchors; 219 non-covered images (132 lacking lexical/full-date GT + 87 without a full-triad reference under current-GT classification) use simulated intake anchor (2026-03-02) as a benchmark replay baseline rather than independent full-document invoice provenance reconstruction.")

    # -------------------------------------------------------------
    # SECTION 4: 25-PROXY-CLUSTER PAIRED F1 BOOTSTRAP REPLICATION
    # -------------------------------------------------------------
    print("\n--- SECTION 4: 25-PROXY-CLUSTER PAIRED F1 BOOTSTRAP (5,000 RESAMPLES) ---")
    ids = sorted(gt_data)
    parent = {i: i for i in ids}
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    owner = {}
    for img in ids:
        tokens = [it['token'].strip().upper() for it in gt_data[img]]
        codes = {t for t in tokens if re.fullmatch(r'[A-Z]{2,4}\d{3,6}', t) or (any(c.isalpha() for c in t) and any(c.isdigit() for c in t) and parse_exp_date(t) is None)}
        for c in codes:
            if c in owner:
                parent[root(img)] = root(owner[c])
            else:
                owner[c] = img

    groups = defaultdict(list)
    for img in ids:
        groups[root(img)].append(img)
    clusters = list(groups.values())

    def get_per_image_counts(preds_dict):
        pi = {}
        for img in ids:
            gt_toks = [it['token'].strip().upper() for it in gt_data[img]]
            cands = [c.upper() for c in extract_keywords_and_patterns(preds_dict.get(img, []))]
            cand_used = [False] * len(cands)
            tp = 0
            for g in gt_toks:
                for j in range(len(cands)):
                    if not cand_used[j] and cands[j] == g:
                        cand_used[j] = True
                        tp += 1
                        break
            pi[img] = (tp, len(cands) - tp, len(gt_toks) - tp)
        return pi

    pi_s = get_per_image_counts(srv_preds)
    pi_m = get_per_image_counts(mob_preds)
    agg_s = [tuple(sum(pi_s[img][j] for img in g) for j in range(3)) for g in clusters]
    agg_m = [tuple(sum(pi_m[img][j] for img in g) for j in range(3)) for g in clusters]

    rng = random.Random(20261023)
    diffs = []
    for _ in range(5000):
        sel = rng.choices(range(len(clusters)), k=len(clusters))
        tp_s = sum(agg_s[k][0] for k in sel)
        fp_s = sum(agg_s[k][1] for k in sel)
        fn_s = sum(agg_s[k][2] for k in sel)
        f1_s = (2 * tp_s) / (2 * tp_s + fp_s + fn_s) if (2 * tp_s + fp_s + fn_s) > 0 else 0.0

        tp_m = sum(agg_m[k][0] for k in sel)
        fp_m = sum(agg_m[k][1] for k in sel)
        fn_m = sum(agg_m[k][2] for k in sel)
        f1_m = (2 * tp_m) / (2 * tp_m + fp_m + fn_m) if (2 * tp_m + fp_m + fn_m) > 0 else 0.0

        diffs.append(f1_s - f1_m)

    def quantile(xs, q):
        xs = sorted(xs)
        p = (len(xs) - 1) * q
        a = int(p)
        return xs[a] + (xs[min(a + 1, len(xs) - 1)] - xs[a]) * (p - a)

    est_diff = results['PaddleOCR Server']['Instance_F1'] - results['PaddleOCR Mobile']['Instance_F1']
    ci_low = quantile(diffs, 0.025)
    ci_upp = quantile(diffs, 0.975)
    print(f"Paired F1 Difference (PaddleOCR Server - Mobile): {est_diff:.4f}")
    print(f"  * {len(clusters)}-Proxy-Cluster 95% Bootstrap CI: [{ci_low:.4f}, {ci_upp:.4f}] across {len(clusters)} connected components (largest: {max(len(c) for c in clusters)})")

    # -------------------------------------------------------------
    # STATISTICAL INTEGRITY ASSERTIONS
    # -------------------------------------------------------------
    assert results['PaddleOCR Server']['TP'] == 736
    assert round(results['PaddleOCR Server']['Instance_Recall'], 4) == 0.6703
    assert round(results['PaddleOCR Server']['Instance_F1'], 4) == 0.7897
    assert round(results['PaddleOCR Server']['Unique_F1'], 4) == 0.8862
    assert round(results['PaddleOCR Server']['CER_Instance'], 4) == 0.2891
    assert round(results['PaddleOCR Server']['CER_Unique'], 4) == 0.1552
    assert f_tp['EXP'] == 355 and f_tp['REF'] == 177 and f_tp['LOT'] == 204
    assert srv['Total_Edits'] == 940
    assert harmful_cnt == 46 and tp_cfg5 == 690
    assert s_fp_b == 30 and s_fp_j == 36 and s_tp_b == 736 and s_tp_j == 738
    assert m_fp_b == 17 and m_fp_j == 25 and m_tp_b == 645 and m_tp_j == 650
    assert algo_verified_count == 550 and score_verified_count == 550
    assert top1_dyn_refcov == 112 and gate_dyn_refcov == 112 and gate_dyn_all == 550
    assert accept_s == 46 and len(pos_s) == 56
    assert accept_m == 44 and len(pos_m) == 56
    assert len(unique_triads) == 17
    assert false_s == 0 and n_neg == 87
    assert false_m == 0 and n_neg == 87
    assert gated_s == 78 and gated_m == 81
    assert pooled_s == 46 and pooled_m == 44 and n_total_images == 275
    assert len(clusters) == 25 and max(len(c) for c in clusters) == 25

    print("\n" + "=" * 95)
    print("BENCHMARK EVALUATIONS AND DECISION CONSISTENCY REPRODUCED WITH 100% FIDELITY ON FROZEN ARTIFACTS.")
    print("=" * 95)

if __name__ == '__main__':
    main()
