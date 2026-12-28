"""Per-value features for S6E12.

Idea (from megayak's "Per-Value TE + GLM-Boosted Shallow Trees" notebook): the competition data was
generated from a 5,000-row original, and the generator gave each *exact value* (and even each decimal
digit) its own attrition rate. So we build integer "keys" and replace each key by its out-of-fold
attrition rate (target encoding).

Keys, for a row with burnout_score 3.6 and monthly_income 6472:
    v_<col>        exact value of every column (27 keys)                       3.6
    d_<col>        decimal digit of the one-decimal columns (11 keys)          6
    i_<col>        integer part of the one-decimal columns (11 keys)           3
    inc_lead3      income in 3-digit chunks from the left: 6472 -> 647, 12345 -> 123
    inc_tail       the rest: 6472 -> 2, 12345 -> 45
    inc_hundreds   6472 -> 64
    inc_thousands  6472 -> 6
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold


def decimal_columns(df, features):
    """Numeric columns stored with one decimal place (float dtype)."""
    return [c for c in features if df[c].dtype.kind == "f"]


# Column pairs whose label effect is not additive and that still help a full additive model, from megayak's
# notebook (likelihood-ratio test on every pair, then kept only if the pair raised held-out AUC on top of an
# additive model of all columns). Used as joint keys for the GLMs, which cannot build interactions themselves.
JOINT_PAIRS = [("engagement_score", "performance_rating"), ("salary_hike_pct", "engagement_score"),
               ("overtime_hours_per_week", "department"), ("overtime_hours_per_week", "work_life_balance_score"),
               ("manager_support_score", "performance_rating"), ("manager_support_score", "engagement_score"),
               ("overtime_hours_per_week", "job_role"), ("work_life_balance_score", "work_mode"),
               ("salary_hike_pct", "department"), ("salary_hike_pct", "job_role")]


def _pair_code(full, c, dec):
    """Coarse code of one column for pair keys: integer part of one-decimal columns, deciles of numbers with
    more than 30 values, otherwise the value itself."""
    x = full[c]
    if c in dec:
        x = np.floor(x + 1e-9)
    if pd.api.types.is_numeric_dtype(x) and x.nunique() > 30:
        return np.asarray(pd.qcut(x, 10, labels=False, duplicates="drop"), dtype=np.int64)
    return pd.factorize(x, sort=True)[0].astype(np.int64)


def build_keys(full, features, pairs=None):
    """Integer-coded keys over train + test rows. Returns (names, matrix of codes, number of codes per key).
    pairs: optional list of (col1, col2) to add as joint keys named j_<col1>__<col2>."""
    dec = decimal_columns(full, features)
    keys = {f"v_{c}": full[c].values for c in features}
    for c in dec:
        x = np.round(full[c].values * 10).astype(np.int64)
        keys[f"d_{c}"] = x % 10
        keys[f"i_{c}"] = x // 10
    v = full["monthly_income"].values.astype(np.int64)
    five = v >= 10000
    keys["inc_lead3"] = np.where(five, v // 100, v // 10) + 100000 * five
    keys["inc_tail"] = np.where(five, v % 100, v % 10) + 100 * five
    keys["inc_hundreds"] = v // 100
    keys["inc_thousands"] = v // 1000
    for c1, c2 in pairs or []:
        a, b = _pair_code(full, c1, dec), _pair_code(full, c2, dec)
        keys[f"j_{c1}__{c2}"] = a * (b.max() + 1) + b

    names = list(keys)
    codes = np.column_stack([pd.factorize(pd.Series(keys[n]))[0] for n in names]).astype(np.int32)
    ncat = codes.max(axis=0) + 1
    return names, codes, ncat


def key_counts(codes):
    """How many train + test rows share each row's key value (trees can trust a common value's encoding more)."""
    return np.column_stack([np.bincount(codes[:, j])[codes[:, j]] for j in range(codes.shape[1])]).astype(np.float32)


def raw_digits(full, features):
    """Decimal digit of each one-decimal column, as plain numeric columns."""
    dec = decimal_columns(full, features)
    return pd.DataFrame({f"dig_{c}": (np.round(full[c].values * 10) % 10).astype(np.float32) for c in dec},
                        index=full.index)


class TEFeatures:
    """Builds the feature matrices for one fold: raw features + decimal digits + per-value TE + key counts.

    Usage:
        fe = TEFeatures(train, test, features, cat_features, y)
        X_tr, X_va, X_test = fe.fold(k, train.fold.to_numpy())
    Parts can be switched off (digits / te / counts) to test them separately.
    """

    def __init__(self, train, test, features, cat_features, y, smooth=20.0, pairs=None):
        from common import to_category
        self.y, self.smooth, self.n = y, smooth, len(train)
        full = pd.concat([train[features], test[features]], ignore_index=True)
        Xc, Xc_test = to_category(train[features], test[features], cat_features)
        self.raw = pd.concat([Xc, Xc_test], ignore_index=True)
        self.digits = raw_digits(full, features)
        self.key_names, self.codes, self.ncat = build_keys(full, features, pairs)
        self.counts = pd.DataFrame(key_counts(self.codes), columns=[f"cnt_{c}" for c in self.key_names])
        self.test_idx = np.arange(self.n, len(full))

    def fold(self, k, folds, digits=True, te=True, counts=True):
        tr, va = np.flatnonzero(folds != k), np.flatnonzero(folds == k)
        mats = []
        if te:
            mats = [pd.DataFrame(E, columns=[f"te_{c}" for c in self.key_names])
                    for E in target_encode_fold(self.codes, self.ncat, self.y, tr, va, self.test_idx, self.smooth)]
        out = []
        for i, idx in enumerate((tr, va, self.test_idx)):
            parts = [self.raw.iloc[idx].reset_index(drop=True)]
            if digits:
                parts.append(self.digits.iloc[idx].reset_index(drop=True))
            if te:
                parts.append(mats[i])
            if counts:
                parts.append(self.counts.iloc[idx].reset_index(drop=True))
            out.append(pd.concat(parts, axis=1))
        return tuple(out)


def _rate(k, t, ncat, prior, smooth):
    s = np.bincount(k, weights=t, minlength=ncat)
    n = np.bincount(k, minlength=ncat)
    return (s + prior * smooth) / (n + smooth)


def target_encode_fold(codes, ncat, y, tr_idx, va_idx, test_idx, smooth=20.0, inner=5, seed=0):
    """Out-of-fold target encoding of every key for one outer fold.

    codes:    key codes for all rows (train rows first, then test rows)
    y:        0/1 labels of the train rows
    tr_idx:   the fold's training rows. Encoded with an *inner* K-fold split, so no row sees its own label.
    va_idx:   the fold's validation rows. Encoded from all of tr_idx.
    test_idx: test rows (positions in `codes`). Encoded from all of tr_idx.
    Rates are smoothed toward the training rate with weight `smooth` (one number, or one per key); unseen values get the prior.
    Returns float32 matrices (E_tr, E_va, E_test), one column per key.
    """
    ya = y[tr_idx].astype(np.float64)
    smooth = np.broadcast_to(smooth, codes.shape[1])
    Ka, Kb, Kt = codes[tr_idx], codes[va_idx], codes[test_idx]
    Ea = np.zeros(Ka.shape, np.float32)
    Eb = np.zeros(Kb.shape, np.float32)
    Et = np.zeros(Kt.shape, np.float32)
    inner_folds = list(StratifiedKFold(inner, shuffle=True, random_state=seed).split(np.zeros(len(tr_idx)), ya))
    for j in range(codes.shape[1]):
        for i, o in inner_folds:
            Ea[o, j] = _rate(Ka[i, j], ya[i], ncat[j], ya[i].mean(), smooth[j])[Ka[o, j]]
        r = _rate(Ka[:, j], ya, ncat[j], ya.mean(), smooth[j])
        Eb[:, j], Et[:, j] = r[Kb[:, j]], r[Kt[:, j]]
    return Ea, Eb, Et
