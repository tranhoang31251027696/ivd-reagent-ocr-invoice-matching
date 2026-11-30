"""
Hungarian Character Error Rate (CER) Module
Computes rectangular matched-pair-optimal Hungarian Character Error Rate using Levenshtein distance.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment


def lev(s1, s2):
    """Compute standard Levenshtein edit distance."""
    m, n = len(s1), len(s2)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if s1[i - 1] == s2[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return dp[m][n]


def compute_hungarian_cer(gt_tokens, cand_tokens):
    """
    Computes rectangular matched-pair-optimal Hungarian edit distance.
    Returns: total_edits, total_gt_chars, cer
    """
    m = len(gt_tokens)
    n = len(cand_tokens)
    total_gt_chars = sum(len(g) for g in gt_tokens)

    if total_gt_chars == 0:
        return 0, 0, 0.0
    if n == 0:
        return total_gt_chars, total_gt_chars, 1.0

    cost_matrix = np.zeros((m, n), dtype=int)
    for i, g in enumerate(gt_tokens):
        for j, c in enumerate(cand_tokens):
            cost_matrix[i, j] = lev(g, c)

    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    edits = 0
    matched_gt = set()
    matched_cand = set()

    for r, c in zip(row_ind, col_ind):
        edits += cost_matrix[r, c]
        matched_gt.add(r)
        matched_cand.add(c)

    for r in range(m):
        if r not in matched_gt:
            edits += len(gt_tokens[r])

    for c in range(n):
        if c not in matched_cand:
            edits += len(cand_tokens[c])

    cer = edits / total_gt_chars
    return edits, total_gt_chars, cer
