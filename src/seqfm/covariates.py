"""Known-future covariates as SeqFM reads them.

SeqFM reads numeric rows.  `encode_covariate` turns one column of one series (its history and, for a known-future
covariate, its values over the forecast horizon) into the rows the benchmarks gave the model: a numeric or boolean
column one row (NaN where missing); a categorical one an indicator row per category but its most common (at most
`max_categories`, the most common first); a row that never varies is left out.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np


def encode_covariate(past, future=None, max_categories: int = 4) -> List[Tuple[np.ndarray, Optional[np.ndarray]]]:
    """past [T] (and future [H] for a known covariate) -> [(past row, future row or None)]."""
    p = np.asarray(past, dtype=object).ravel()
    f = None if future is None else np.asarray(future, dtype=object).ravel()
    both = p if f is None else np.concatenate([p, f])
    try:
        num = np.array([np.nan if v is None else float(v) for v in both], dtype=np.float64)
        rows = [num]
    except (TypeError, ValueError):
        lab = np.array(["" if v is None else str(v) for v in both])
        cats, counts = np.unique(lab, return_counts=True)
        order = [c for _, c in sorted(zip(-counts, cats))]
        rows = [(lab == c).astype(np.float64) for c in order[1:1 + max_categories]]
    out = []
    for r in rows:
        fin = r[np.isfinite(r)]
        if len(fin) < 2 or np.all(fin == fin[0]):
            continue
        out.append((r[:len(p)], None if f is None else r[len(p):]))
    return out


def encode_known(columns: Sequence[Tuple[Sequence, Sequence]], max_categories: int = 4
                 ) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Several known-future columns of one series, each (history, future) -> the numeric (history, future) rows
    SeqFM reads, in the columns' order."""
    out: List[Tuple[np.ndarray, np.ndarray]] = []
    for past, future in columns:
        out += encode_covariate(past, future, max_categories)
    return out
