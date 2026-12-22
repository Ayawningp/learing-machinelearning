"""E002: GLM-boosted XGBoost, a port of glm_boost_xgb (GLM_Boosted_Trees.ipynb, after megayak's notebook).

Per-value target encodings -> logistic regression (glm_te) -> depth-3 XGBoost started from the GLM's logit.
Same keys, smoothing, GLM and XGBoost settings as the notebook. Two changes the runner forces:
- every key's categories, pair deciles, value counts, scaler and one-hot are learned from training rows only
  (the notebook built keys and counts over train + test);
- early stopping uses a 10% stratified holdout of the training rows, not the scoring fold. Encodings and the GLM
  are fitted on the other 90%, and the holdout is encoded the way validation rows are.
"""
import time

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

SMOOTH = 20.0
JOINT_PAIRS = [("engagement_score", "performance_rating"), ("salary_hike_pct", "engagement_score"),
               ("overtime_hours_per_week", "department"), ("overtime_hours_per_week", "work_life_balance_score"),
               ("manager_support_score", "performance_rating"), ("manager_support_score", "engagement_score"),
               ("overtime_hours_per_week", "job_role"), ("work_life_balance_score", "work_mode"),
               ("salary_hike_pct", "department"), ("salary_hike_pct", "job_role")]
GLM_PARAMS = dict(C=0.3, solver="newton-cholesky", max_iter=200, tol=1e-7)
XGB_PARAMS = dict(n_estimators=30_000, learning_rate=0.03, max_depth=3, subsample=0.8, colsample_bytree=0.5,
                  min_child_weight=5, reg_lambda=1.0, max_bin=256, tree_method="hist", enable_categorical=True,
                  eval_metric="auc", early_stopping_rounds=200)


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def codes_of(values, cats):
    """Integer code of each value in the training categories; unseen values get -1."""
    return pd.Categorical(values, categories=cats).codes.astype(np.int64)


class Encoder:
    """Keys, target encodings, counts and model inputs, all learned from the rows passed to __init__."""

    def __init__(self, X, y):
        self.features = list(X.columns)
        self.text = [c for c in X.columns if X[c].dtype == object or pd.api.types.is_string_dtype(X[c])]
        self.dec = [c for c in X.columns if X[c].dtype.kind == "f"]
        self.raw_cats = {c: sorted(X[c].unique()) for c in self.text}
        # pair codes: integer part of decimal columns, deciles above 30 values, else the value itself
        self.pair_spec = {}
        for c in {c for pair in JOINT_PAIRS for c in pair}:
            x = self._pair_base(X, c)
            if c not in self.text and x.nunique() > 30:
                self.pair_spec[c] = ("bins", np.unique(np.quantile(x, np.linspace(0, 1, 11))))
            else:
                self.pair_spec[c] = ("cats", sorted(pd.unique(x)))
        self.pair_size = {c: (len(s[1]) - 1 if s[0] == "bins" else len(s[1])) + 1 for c, s in self.pair_spec.items()}
        keys = self.raw_keys(X)
        self.key_names = list(keys)
        self.key_cats = {n: np.unique(v) for n, v in keys.items()}
        C = self.codes(keys)
        self.ncat = np.array([len(self.key_cats[n]) for n in self.key_names])
        self.counts = [np.bincount(C[:, j], minlength=self.ncat[j]) for j in range(C.shape[1])]
        y = np.asarray(y, dtype=np.float64)
        self.prior = y.mean()
        self.rates = [(np.bincount(C[:, j], weights=y, minlength=self.ncat[j]) + self.prior * SMOOTH)
                      / (self.counts[j] + SMOOTH) for j in range(C.shape[1])]
        # out-of-fold encodings of the fitting rows themselves (inner 5-fold, as in the notebook)
        E = np.zeros(C.shape, np.float32)
        for i, o in StratifiedKFold(5, shuffle=True, random_state=0).split(np.zeros(len(y)), y):
            p = y[i].mean()
            for j in range(C.shape[1]):
                s = np.bincount(C[i, j], weights=y[i], minlength=self.ncat[j])
                n = np.bincount(C[i, j], minlength=self.ncat[j])
                E[o, j] = ((s + p * SMOOTH) / (n + SMOOTH))[C[o, j]]
        self.fit_te = E
        self.fit_codes = C
        self.onehot_cols = [(c, v) for c in self.text for v in self.raw_cats[c]]
        self.scaler = StandardScaler().fit(logit(E))

    def _pair_base(self, X, c):
        return np.floor(X[c] + 1e-9) if c in self.dec else X[c]

    def _pair_code(self, X, c):
        kind, spec = self.pair_spec[c]
        x = self._pair_base(X, c)
        if kind == "bins":
            return np.clip(np.searchsorted(spec, x.to_numpy(), side="left") - 1, 0, len(spec) - 2)
        return codes_of(x, spec) + 1  # 0 = unseen

    def raw_keys(self, X):
        keys = {}
        for c in self.features:
            keys[f"v_{c}"] = codes_of(X[c], self.raw_cats[c]) if c in self.text else X[c].to_numpy()
        for c in self.dec:
            x = np.round(X[c].to_numpy() * 10).astype(np.int64)
            keys[f"d_{c}"], keys[f"i_{c}"] = x % 10, x // 10
        v = X["monthly_income"].to_numpy().astype(np.int64)
        five = v >= 10000
        keys["inc_lead3"] = np.where(five, v // 100, v // 10) + 100000 * five
        keys["inc_tail"] = np.where(five, v % 100, v % 10) + 100 * five
        keys["inc_hundreds"] = v // 100
        keys["inc_thousands"] = v // 1000
        for c1, c2 in JOINT_PAIRS:
            keys[f"j_{c1}__{c2}"] = self._pair_code(X, c1) * self.pair_size[c2] + self._pair_code(X, c2)
        return keys

    def codes(self, keys):
        return np.column_stack([codes_of(keys[n], self.key_cats[n]) for n in self.key_names])

    def encode(self, X):
        """(target encodings, value counts) of new rows from the fitting rows; unseen values get the prior and 0."""
        C = self.codes(self.raw_keys(X))
        E = np.empty(C.shape, np.float32)
        N = np.empty(C.shape, np.float32)
        for j in range(C.shape[1]):
            seen = C[:, j] >= 0
            E[:, j] = np.where(seen, self.rates[j][np.maximum(C[:, j], 0)], self.prior)
            N[:, j] = np.where(seen, self.counts[j][np.maximum(C[:, j], 0)], 0)
        return E, N

    def fit_parts(self):
        C = self.fit_codes
        N = np.column_stack([self.counts[j][C[:, j]] for j in range(C.shape[1])]).astype(np.float32)
        return self.fit_te, N

    def glm_inputs(self, X, E):
        onehot = np.column_stack([(X[c] == v).to_numpy() for c, v in self.onehot_cols]).astype(np.float32)
        return np.hstack([self.scaler.transform(logit(E)), onehot]).astype(np.float32)

    def tree_inputs(self, X, E, N):
        R = X.copy()
        for c in R.columns:
            if R[c].dtype == bool:
                R[c] = R[c].astype(int)
        for c in self.text:
            R[c] = pd.Categorical(R[c], categories=self.raw_cats[c])
        R = R.reset_index(drop=True)
        digits = pd.DataFrame({f"dig_{c}": (np.round(X[c].to_numpy() * 10) % 10).astype(np.float32) for c in self.dec})
        te = pd.DataFrame(E, columns=[f"te_{n}" for n in self.key_names])
        cnt = pd.DataFrame(N, columns=[f"cnt_{n}" for n in self.key_names])
        return pd.concat([R, digits, te, cnt], axis=1)


def fit(X, y, seed):
    t0 = time.time()
    target = (y == "Yes").astype(int).to_numpy()
    X_fit, X_es, y_fit, y_es = train_test_split(X, target, test_size=0.1, stratify=target, random_state=seed)
    X_fit, X_es = X_fit.reset_index(drop=True), X_es.reset_index(drop=True)

    enc = Encoder(X_fit, y_fit)
    E_fit, N_fit = enc.fit_parts()
    E_es, N_es = enc.encode(X_es)
    glm = LogisticRegression(**GLM_PARAMS).fit(enc.glm_inputs(X_fit, E_fit), y_fit)
    z_fit = glm.decision_function(enc.glm_inputs(X_fit, E_fit))
    z_es = glm.decision_function(enc.glm_inputs(X_es, E_es))
    print(f"    {len(enc.key_names)} keys, encoded and GLM fitted in {time.time() - t0:.0f}s")

    booster = xgb.XGBClassifier(**XGB_PARAMS, random_state=seed)
    booster.fit(enc.tree_inputs(X_fit, E_fit, N_fit), y_fit, base_margin=z_fit,
                eval_set=[(enc.tree_inputs(X_es, E_es, N_es), y_es)], base_margin_eval_set=[z_es], verbose=False)
    trees = booster.best_iteration + 1
    print(f"    {trees} trees, fold fitted in {time.time() - t0:.0f}s")
    return {"enc": enc, "glm": glm, "booster": booster, "trees": trees}


def predict(model, X):
    enc = model["enc"]
    X = X.reset_index(drop=True)
    E, N = enc.encode(X)
    z = model["glm"].decision_function(enc.glm_inputs(X, E))
    margin = model["booster"].predict(enc.tree_inputs(X, E, N), base_margin=z, output_margin=True,
                                      iteration_range=(0, model["trees"]))
    return 1 / (1 + np.exp(-np.asarray(margin, dtype=float)))
