import re
KW_REF = ['REF', 'Ref', 'Cat.', 'CAT', 'Catalog', 'P/N']
KW_LOT = ['LOT', 'Lot', 'BATCH', 'Batch', 'BN', 'Bn']
KW_EXP = ['EXP', 'Exp', 'USE BY', 'Use by', 'BEST BEFORE', 'HSD']
RE_REF_CODE = re.compile('\\b([A-Z]{2,4}\\d{3,5})\\b')
RE_LOT_CODE = re.compile('\\b(\\d{3,4}[A-Z]{2,3})\\b')
RE_LOT_CODE2 = re.compile('\\b(\\d{4}[A-Z]{2,3})\\b')
RE_DATE_ISO = re.compile('\\b(\\d{4}[-/]\\d{2}(?:[-/]\\d{2})?)\\b')
RE_DATE_YYMM = re.compile('\\b(\\d{6})\\b')
RE_DATE_DMY = re.compile('\\b(\\d{1,2}[-/]\\d{1,2}[-/]\\d{2,4})\\b')

def extract_keywords_and_patterns(raw_preds):
    """
    Extracts high-confidence domain tokens (REF, LOT, DATE) from raw OCR predictions.
    Separates keywords from actual code values.
    """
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
                    val = re.sub('^[:\\.\\s\\(\\)\\[\\]\\-]+', '', val).strip()
                    first_tok = val.split()[0] if val else ''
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
