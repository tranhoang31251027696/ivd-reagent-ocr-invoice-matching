"""
Candidate Extraction Module — Alphanumeric Grammar & Regex Parsing (Algorithm 1)
Extracts candidate product identifiers (REF, LOT, EXP) from raw OCR prediction tokens.
"""

import re
from datetime import datetime

# Regex token patterns
RE_REF_CODE = re.compile(r'\b([A-Z]{2,4}\d{3,5})\b')
RE_LOT_CODE = re.compile(r'\b(\d{3,4}[A-Z]{2,3})\b')
RE_LOT_CODE2 = re.compile(r'\b(\d{4}[A-Z]{2,3})\b')
RE_DATE_ISO = re.compile(r'\b(\d{4}[-/]\d{2}(?:[-/]\d{2})?)\b')
RE_DATE_DMY = re.compile(r'\b(\d{1,2}[-/]\d{1,2}[-/]\d{2,4})\b')
RE_DATE_YYMM = re.compile(r'\b(\d{6})\b')

KW_REF = ['REF', 'Ref', 'Cat.', 'CAT', 'Catalog', 'P/N']
KW_LOT = ['LOT', 'Lot', 'BATCH', 'Batch', 'BN', 'Bn']
KW_EXP = ['EXP', 'Exp', 'USE BY', 'Use by', 'BEST BEFORE', 'HSD']

LETTER_TO_DIGIT = {'O': '0', 'I': '1', 'S': '5', 'B': '8', 'Z': '2', 'G': '6'}
DIGIT_TO_LETTER = {'0': 'O', '1': 'I', '5': 'S', '8': 'B', '2': 'Z', '6': 'G'}


def extract_keywords_and_patterns(raw_preds):
    """Extract candidate REF, LOT, and EXP tokens from raw OCR prediction lines."""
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


def parse_exp_date(date_str):
    """Normalize expiration date string into standard ISO YYYY-MM-DD or YYYY-MM."""
    if not date_str:
        return None
    s = date_str.strip()
    m_iso = re.match(r'^(\d{4})[-/](\d{2})[-/](\d{2})$', s)
    if m_iso:
        y, m, d = m_iso.groups()
        return f"{y}-{m}-{d}"
    m_dmy = re.match(r'^(\d{2})[-/](\d{2})[-/](\d{4})$', s)
    if m_dmy:
        d, m, y = m_dmy.groups()
        return f"{y}-{m}-{d}"
    m_yymmdd = re.match(r'^(\d{2})(\d{2})(\d{2})$', s)
    if m_yymmdd:
        y, m, d = m_yymmdd.groups()
        return f"20{y}-{m}-{d}"
    m_month = re.match(r'^(\d{4})[-/](\d{2})$', s)
    if m_month:
        y, m = m_month.groups()
        return f"{y}-{m}"
    return None
