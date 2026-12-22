#!/usr/bin/env python3
"""explab: a gated experiment runner for tabular Kaggle and open-ended analysis.

One file on purpose: `init` copies it into the project, so every tool that can
run Python there gets the same gates. State is plain files:

    explab.json                    project settings, locked fold fingerprint
    experiments/log.csv            one row per experiment (rebuilt, never edit)
    experiments/E001/              proposal.json, state.json, experiment.py, outputs
    reviews/                       what was learned each time the loop stalled

experiment.py defines, for mode "model":     fit(X, y, seed) -> model
                                             predict(model, X) -> predictions
                       for mode "analysis":  run(data_dir) -> {summary, outcome, numbers}
"""
import argparse
import ast
import hashlib
import importlib.util
import json
import os
import re
import shutil
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

CONFIG = Path("explab.json")
EXP = Path("experiments")
REVIEWS = Path("reviews")
CHECKED = Path("experiments/checked.json")
STALL_LIMIT = 3
REPEAT_SIMILARITY = 0.8
LOWER_IS_BETTER = {"logloss", "rmse", "rmsle", "mae"}
BUILTIN = LOWER_IS_BETTER | {"roc_auc", "average_precision", "r2", "accuracy", "balanced_accuracy", "f1_macro", "qwk"}
EVIDENCE = {
    "kaggle": {"baseline", "error_analysis", "public_notebook", "user_idea"},
    "analysis": {"baseline", "error_analysis", "literature", "eda", "user_idea"},
}
OUTCOMES = {"supported", "refuted", "inconclusive"}
STOPWORDS = set("a an the to of on in for with and or by from into using use add try new model".split())


def block(msg):
    raise SystemExit(f"BLOCKED: {msg}")


# ---------------------------------------------------------------- files
def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2), encoding="utf-8")


def read_table(path):
    return pd.read_parquet(path) if Path(path).suffix == ".parquet" else pd.read_csv(path)


def config():
    if not CONFIG.exists():
        block("no explab.json here. Run from the project folder, or start one with `init`.")
    return read_json(CONFIG)


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def proposal_hash(eid):
    return hashlib.sha256(json.dumps(read_json(EXP / eid / "proposal.json"), sort_keys=True).encode()).hexdigest()


def folds_hash(folds, id_col):
    """Hash the assignment itself, so line endings or row order don't matter."""
    pairs = sorted(folds[id_col].astype(str) + ":" + folds["fold"].astype(str))
    return hashlib.sha256("\n".join(pairs).encode()).hexdigest()


def mark_checked(path):
    """Remember exact file contents that passed a check; the hook compares against this."""
    seen = read_json(CHECKED) if CHECKED.exists() else {}
    seen[file_hash(path)] = {"file": str(path), "at": now()}
    CHECKED.parent.mkdir(exist_ok=True)
    write_json(CHECKED, seen)


def now():
    return datetime.now().isoformat(timespec="seconds")


def experiments():
    """[(id, proposal, state)] in order."""
    return [(d.name, read_json(d / "proposal.json"), read_json(d / "state.json")) for d in sorted(EXP.glob("E*"))]


def get_state(eid):
    if not (EXP / eid / "state.json").exists():
        block(f"there is no experiment {eid}.")
    return read_json(EXP / eid / "state.json")


def set_state(eid, **changes):
    write_json(EXP / eid / "state.json", {**read_json(EXP / eid / "state.json"), **changes})
    rebuild_log()


def rebuild_log():
    rows = []
    for eid, p, s in experiments():
        ev = p["evidence"]
        rows.append({
            "id": eid, "status": s["status"], "verdict": s.get("verdict"), "title": p["title"], "change": p["change"],
            "hypothesis": p["hypothesis"], "evidence": ev["type"], "source": ev.get("url") or ev.get("experiment"),
            "score": s.get("score"), "compared_to": s.get("compared_to"), "gain": s.get("gain"), "noise": s.get("noise"),
            "expected_gain": p.get("expected_gain"), "kill_below": p["kill_below"], "lesson": s.get("lesson"),
            "seconds": s.get("seconds"), "run_at": s.get("run_at"),
        })
    pd.DataFrame(rows).to_csv(EXP / "log.csv", index=False)


# ---------------------------------------------------------------- loop state
def best_model():
    """The current champion: the latest baseline or confirmed gain."""
    wins = [e for e, _, s in experiments() if s.get("verdict") in ("baseline", "gain")]
    return wins[-1] if wins else None


def stall_count():
    """Straight completed experiments that taught nothing usable, since the last win or review."""
    last_review = max((read_json(f)["after"] for f in REVIEWS.glob("*.json")), default="")
    n = 0
    for eid, _, s in experiments():
        if eid <= last_review or s["status"] != "done":
            continue
        n = n + 1 if s["verdict"] in ("no_gain", "inconclusive") else 0
    return n


def reviewed_last():
    """True when a stall review happened and nothing has been completed since."""
    done = [e for e, _, s in experiments() if s["status"] == "done"]
    return bool(done) and any(read_json(f)["after"] == done[-1] for f in REVIEWS.glob("*.json"))


def words(text):
    return set(re.findall(r"[a-z0-9_.]+", text.lower())) - STOPWORDS


def no_numbers(tokens):
    return {t for t in tokens if not re.fullmatch(r"[0-9.e]+", t)}


def similar(change):
    """Earlier completed experiments ranked by word overlap with this change."""
    a, out = words(change), []
    for eid, p, s in experiments():
        if s["status"] == "done":
            b = words(p["change"])
            overlap = len(a & b) / max(len(a | b), 1)
            if no_numbers(a) == no_numbers(b) != set():
                overlap = 1.0  # the same knob with another value
            out.append((overlap, eid, p["change"], s["verdict"]))
    return sorted(out, reverse=True)


# ---------------------------------------------------------------- data checks
def check_folds(folds, train, id_col):
    if not {id_col, "fold"} <= set(folds.columns):
        block(f"the fold file needs columns '{id_col}' and 'fold'.")
    if folds[id_col].duplicated().any() or set(folds[id_col]) != set(train[id_col]):
        block("folds must cover every training row exactly once.")
    if folds["fold"].nunique() < 2:
        block("folds must contain at least 2 different folds.")


def make_folds(train, c, kind, k, seed, group):
    from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold
    y = train[c["target"]]
    if kind == "group":
        if not group:
            block("--fold-kind group needs --group COLUMN.")
        parts = GroupKFold(k).split(train, y, train[group])
    elif kind == "stratified":
        parts = StratifiedKFold(k, shuffle=True, random_state=seed).split(train, y)
    else:
        parts = KFold(k, shuffle=True, random_state=seed).split(train)
    fold = np.empty(len(train), dtype=int)
    for i, (_, valid) in enumerate(parts):
        fold[valid] = i
    return pd.DataFrame({c["id"]: train[c["id"]], "fold": fold})


def find_target_copies(train, c):
    """Columns that nearly determine the target on their own. Usually a leak."""
    from sklearn.metrics import roc_auc_score
    y, found = train[c["target"]], []
    for col in train.columns.drop([c["id"], c["target"]]):
        x = train[col]
        few = 1 < x.nunique() <= 50
        if few and y.nunique() > 1 and train.groupby(col)[c["target"]].nunique().max() == 1:
            found.append(col)
        elif pd.api.types.is_numeric_dtype(x) and x.nunique() > 1:
            filled = x.fillna(x.median())
            if y.nunique() == 2:
                auc = roc_auc_score(y, filled)
                strong = max(auc, 1 - auc) > 0.999
            else:
                strong = pd.api.types.is_numeric_dtype(y) and abs(filled.corr(y, method="spearman")) > 0.999
            if strong:
                found.append(col)
    return found


# ---------------------------------------------------------------- scoring
def compute_metric(c, y, p, classes):
    from sklearn import metrics as m
    name = c["metric"]
    if name not in BUILTIN:
        return float(load_module(Path("metric.py"), "metric").score(y, p))
    multi = getattr(p, "ndim", 1) == 2
    if name == "roc_auc":
        return m.roc_auc_score(y, p, multi_class="ovr", labels=classes) if multi else m.roc_auc_score(y, p)
    if name == "logloss":
        return m.log_loss(y, p, labels=classes)
    if name == "average_precision":
        return m.average_precision_score(y, p, pos_label=classes[-1])
    return {
        "rmse": lambda: float(np.sqrt(m.mean_squared_error(y, p))),
        "rmsle": lambda: float(np.sqrt(m.mean_squared_log_error(y, p))),
        "mae": lambda: m.mean_absolute_error(y, p),
        "r2": lambda: m.r2_score(y, p),
        "accuracy": lambda: m.accuracy_score(y, p),
        "balanced_accuracy": lambda: m.balanced_accuracy_score(y, p),
        "f1_macro": lambda: m.f1_score(y, p, average="macro"),
        "qwk": lambda: m.cohen_kappa_score(y, p, weights="quadratic"),
    }[name]()


def check_predictions(p, n, c, classes):
    p = np.asarray(p)
    if len(p) != n:
        raise ValueError(f"predict returned {len(p)} rows for {n} inputs")
    if pd.isna(p).any():
        raise ValueError("predict returned missing values")
    if c["prediction"] != "label":
        p = p.astype(float)
        if not np.isfinite(p).all():
            raise ValueError("predict returned infinite values")
    if c["prediction"] == "proba":
        if p.min() < 0 or p.max() > 1:
            raise ValueError("predict must return probabilities between 0 and 1")
        want = (n,) if len(classes) == 2 else (n, len(classes))
        if p.shape != want:
            raise ValueError(f"predict returned shape {p.shape}, expected {want} (columns in sorted class order)")
    elif p.ndim != 1:
        raise ValueError(f"predict returned shape {p.shape}, expected one value per row")
    return p


def pred_frame(ids, p, c, classes):
    cols = {"pred": p} if p.ndim == 1 else {f"pred_{k}": p[:, i] for i, k in enumerate(classes)}
    return pd.DataFrame({c["id"]: np.asarray(ids), **cols})


def pred_values(frame):
    cols = [x for x in frame.columns if x.startswith("pred")]
    return frame[cols[0]].to_numpy() if len(cols) == 1 else frame[cols].to_numpy()


# ---------------------------------------------------------------- running
def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_model_data(c):
    train = read_table(c["train"])
    folds = pd.read_csv(c["folds"])
    check_folds(folds, train, c["id"])
    if folds_hash(folds, c["id"]) != c["folds_hash"]:
        block("Folds changed since the project started, so scores would not be comparable. Restore the fold file.")
    fold = train[[c["id"]]].merge(folds, on=c["id"], how="left")["fold"].to_numpy()
    test = read_table(c["test"]) if c.get("test") else None
    return train, fold, test


def run_model(eid, p, c):
    leaks = [x for x in c["suspicious"] if x not in c["allowed_features"]]
    if leaks:
        block(f"these columns nearly determine the target by themselves: {', '.join(leaks)}. Drop them with "
              "`drop-feature COLUMN`, or use `allow-feature COLUMN --reason ...` if they are known at prediction time.")
    source = (EXP / eid / "experiment.py").read_text(encoding="utf-8")
    named = [Path(c[k]).name for k in ("train", "test", "folds", "sample_submission") if c.get(k)] + ["oof.csv"]
    for name in named:
        if name in source:
            block(f"experiment.py mentions {name}. Use only what fit and predict are given, or leakage checks mean nothing.")
    train, fold, test = load_model_data(c)
    y = train[c["target"]]
    classes = sorted(y.unique()) if c["prediction"] != "value" else []
    features = [x for x in train.columns if x not in {c["id"], c["target"], *c["dropped_features"]}]
    X = train[features].copy()
    T = None
    if test is not None:
        missing = [x for x in features if x not in test.columns]
        if missing:
            block(f"columns in train but not in test: {', '.join(missing)}. Drop them with `drop-feature COLUMN`.")
        T = test[features].copy()
    for other in p.get("uses_oof", []):
        for frame, ids, name in [(X, train[c["id"]], "oof.csv"), (T, None if test is None else test[c["id"]], "test.csv")]:
            if frame is not None:
                add = pd.read_csv(EXP / other / name).set_index(c["id"]).loc[ids]
                for col in add.columns:
                    frame[col.replace("pred", f"oof_{other}", 1)] = add[col].to_numpy()

    mod = load_module(EXP / eid / "experiment.py", "experiment")
    oof, test_preds, fold_scores = None, [], {}
    for k in sorted(np.unique(fold)):
        tr, va = fold != k, fold == k
        # fit sees training folds only: no validation rows, no test rows, no ids.
        model = mod.fit(X[tr].reset_index(drop=True), y[tr].reset_index(drop=True), c["seed"])
        pv = check_predictions(mod.predict(model, X[va].reset_index(drop=True)), int(va.sum()), c, classes)
        if oof is None:
            oof = np.empty((len(X), *pv.shape[1:]), dtype=object if c["prediction"] == "label" else float)
        oof[va] = pv
        fold_scores[str(k)] = compute_metric(c, y[va].to_numpy(), pv, classes)
        if T is not None:
            test_preds.append(check_predictions(mod.predict(model, T.copy()), len(T), c, classes))
        print(f"  fold {k}: {fold_scores[str(k)]:.5f}")
    if c["prediction"] == "label":
        oof = np.array(oof.tolist())
    pred_frame(train[c["id"]], oof, c, classes).to_csv(EXP / eid / "oof.csv", index=False)
    if T is not None:
        if c["prediction"] == "label":
            votes = pd.DataFrame(np.array(test_preds).T).mode(axis=1)[0].to_numpy()
            combined = votes.astype(np.array(test_preds).dtype)
        else:
            combined = np.mean(test_preds, axis=0)
        pred_frame(test[c["id"]], combined, c, classes).to_csv(EXP / eid / "test.csv", index=False)
    return {"score": float(compute_metric(c, y.to_numpy(), oof, classes)),
            "fold_scores": {k: float(v) for k, v in fold_scores.items()},
            **judge(fold_scores, p, c)}


def judge(fold_scores, p, c):
    """Compare fold by fold with the current best. Paired differences cancel out how hard each fold is."""
    ref = best_model()
    if ref is None:
        return {"verdict": "baseline"}
    before = get_state(ref)["fold_scores"]
    sign = -1 if c["direction"] == "minimize" else 1
    diff = np.array([sign * (fold_scores[k] - before[k]) for k in fold_scores])
    gain, noise = float(diff.mean()), float(2 * diff.std(ddof=1) / np.sqrt(len(diff)))
    won = gain > noise and gain > 0 and gain >= p["kill_below"]
    return {"verdict": "gain" if won else "no_gain", "compared_to": ref, "gain": gain, "noise": noise}


def run_analysis(eid, p, c):
    out = load_module(EXP / eid / "experiment.py", "experiment").run(c["data_dir"])
    if out["outcome"] not in OUTCOMES:
        raise ValueError(f"outcome must be one of {sorted(OUTCOMES)}")
    if not out["summary"] or not out["numbers"]:
        raise ValueError("run must return a summary and the numbers behind it")
    write_json(EXP / eid / "finding.json", json.loads(json.dumps(out, default=float)))
    return {"verdict": out["outcome"], "summary": out["summary"]}


# ---------------------------------------------------------------- commands
def cmd_init(a):
    if CONFIG.exists():
        block("this folder already has a project.")
    c = {"name": a.name, "kind": a.kind, "slug": a.slug, "seed": a.seed, "created": now(), "question": a.question,
         "answered_when": a.answered_when, "data_dir": a.data_dir, "suspicious": [], "allowed_features": {},
         "dropped_features": []}
    if a.kind == "analysis" and not (a.question and a.answered_when):
        block("an open-ended project needs --question and --answered-when.")
    modelling = a.kind == "kaggle" or a.train
    if modelling:
        for k in ("metric", "prediction", "target", "id", "train"):
            if not getattr(a, k):
                block(f"a modelling project needs --{k}.")
        direction = a.direction or ("minimize" if a.metric in LOWER_IS_BETTER else "maximize" if a.metric in BUILTIN else None)
        if direction is None:
            block("a custom metric needs --direction, and a metric.py that defines score(y, pred).")
        c.update(metric=a.metric, direction=direction, prediction=a.prediction, target=a.target, id=a.id, train=a.train,
                 test=a.test, sample_submission=a.sample_submission, folds=a.folds or "folds.csv")
        c["data_dir"] = a.data_dir or str(Path(a.train).parent)
        train = read_table(a.train)
        if train[a.id].duplicated().any():
            block(f"training ids in '{a.id}' are not unique.")
        if train[a.target].isna().any():
            block(f"the target '{a.target}' has missing values.")
        if not a.folds:
            kind = a.fold_kind or ("kfold" if a.prediction == "value" else "stratified")
            make_folds(train, c, kind, a.n_folds, a.seed, a.group).to_csv("folds.csv", index=False)
        folds = pd.read_csv(c["folds"])
        check_folds(folds, train, a.id)
        c["folds_hash"] = folds_hash(folds, a.id)
        c["suspicious"] = find_target_copies(train, c)
    EXP.mkdir(exist_ok=True)
    REVIEWS.mkdir(exist_ok=True)
    Path("eda").mkdir(exist_ok=True)
    write_json(CONFIG, c)
    if Path(__file__).resolve() != Path("explab.py").resolve():
        shutil.copy(__file__, "explab.py")
    ignore = Path(".gitignore")
    old = ignore.read_text(encoding="utf-8") if ignore.exists() else ""
    ignore.write_text(old + "\n# explab: large or private files\ndata/\nexperiments/*/oof.csv\nexperiments/*/test.csv\n"
                      "experiments/*/submission.csv\nkaggle.json\n__pycache__/\n", encoding="utf-8")
    print(f"Project '{a.name}' ready.")
    if c["suspicious"]:
        print(f"WARNING possible leaks, runs are blocked until resolved: {', '.join(c['suspicious'])}")


def check_proposal(p, c):
    model = p.get("mode") == "model"
    if p.get("mode") not in ("model", "analysis"):
        block("mode must be 'model' or 'analysis'.")
    if model and "folds" not in c:
        block("this project has no modelling setup (train, target, metric, folds).")
    for f in ["title", "change", "hypothesis", "evidence", "kill_below"] + (["expected_gain"] if model else []):
        if p.get(f) in (None, "", {}):
            block(f"the proposal is missing '{f}'.")
    if model and not all(isinstance(p[f], (int, float)) for f in ("expected_gain", "kill_below")):
        block("expected_gain and kill_below must be numbers in units of the metric.")
    if model and p["kill_below"] < 0:
        block("kill_below can't be negative: a worse score is never a gain.")

    ev, allowed = p["evidence"], EVIDENCE[c["kind"]]
    if ev.get("type") not in allowed:
        block(f"evidence type '{ev.get('type')}' is not used in {c['kind']} projects. Choose from: {', '.join(sorted(allowed))}.")
    if not ev.get("detail"):
        block("evidence needs a 'detail' saying what was observed.")
    if model and (best_model() is None) != (ev["type"] == "baseline"):
        block("the first model must be a baseline, and only the first one.")
    if ev["type"] in ("public_notebook", "literature") and not ev.get("url"):
        block(f"{ev['type']} evidence needs a 'url'.")
    if ev["type"] == "public_notebook":
        if not ev.get("author"):
            block("credit the notebook's author.")
        if len(ev.get("ideas", [])) != 1:
            block("take exactly one idea from public notebooks per experiment, listed in evidence.ideas.")
    done = {e for e, _, s in experiments() if s["status"] == "done"}
    needed = ([ev.get("experiment")] if ev["type"] == "error_analysis" else []) + p.get("uses_oof", [])
    for e in needed:
        if e not in done:
            block(f"'{e}' is not a completed experiment.")
    for e in p.get("uses_oof", []):
        if not (EXP / e / "oof.csv").exists():
            block(f"{e} has no out-of-fold predictions.")


def cmd_propose(a):
    c, p = config(), read_json(a.file)
    for eid, _, s in experiments():
        if s["status"] == "scored":
            block(f"{eid} has a result that isn't logged. Use `log {eid} --lesson ...` first.")
        if s["status"] not in ("done", "abandoned"):
            block(f"{eid} is still open ({s['status']}). Finish it or `abandon` it.")
    if stall_count() >= STALL_LIMIT:
        block(f"{STALL_LIMIT} experiments in a row gave no usable gain. Go back to error analysis: run `errors` on the "
              "best model, write what you learned, then `review --file FILE`.")
    check_proposal(p, c)
    if reviewed_last() and p["evidence"]["type"] not in ("error_analysis", "eda", "literature"):
        block("the first experiment after a stall review must use error_analysis evidence.")
    near = similar(p["change"])
    if near and near[0][0] >= REPEAT_SIMILARITY and not p.get("differs_because"):
        _, eid, change, verdict = near[0]
        block(f"this looks like {eid} ('{change}', {verdict}). Pick something else, or add 'differs_because'.")
    eid = f"E{len(list(EXP.glob('E*'))) + 1:03d}"
    (EXP / eid).mkdir()
    write_json(EXP / eid / "proposal.json", p)
    write_json(EXP / eid / "state.json", {"status": "proposed", "proposed_at": now()})
    rebuild_log()
    print(f"{eid} proposed. Closest earlier experiments:")
    for sim, e, change, verdict in near[:3]:
        print(f"  {e} {verdict:12} {change}  (overlap {sim:.0%})")
    print("Show it to the user and wait for a yes before approving.")


def cmd_approve(a):
    if get_state(a.id)["status"] != "proposed":
        block(f"{a.id} is not waiting for approval.")
    set_state(a.id, status="approved", approved_at=now(), approval_note=a.note, proposal_hash=proposal_hash(a.id))
    print(f"{a.id} approved. Write {(EXP / a.id / 'experiment.py').as_posix()}, then `run {a.id}`.")


def cmd_abandon(a):
    if get_state(a.id)["status"] in ("scored", "done"):
        block(f"{a.id} has a result. Log it instead of abandoning it.")
    set_state(a.id, status="abandoned", lesson=a.reason)


def cmd_run(a):
    c, s = config(), get_state(a.id)
    if s["status"] in ("scored", "done"):
        block(f"{a.id} already has a result. Another variation is another experiment.")
    if s["status"] not in ("approved", "crashed"):
        block(f"{a.id} is not approved.")
    if proposal_hash(a.id) != s["proposal_hash"]:
        block(f"{a.id}'s proposal changed after approval. Restore it, or abandon it and propose again.")
    if not (EXP / a.id / "experiment.py").exists():
        block(f"write experiments/{a.id}/experiment.py first.")
    p, start = read_json(EXP / a.id / "proposal.json"), time.time()
    record = {"run_at": now(), "code_hash": file_hash(EXP / a.id / "experiment.py"), "attempts": s.get("attempts", 0) + 1}
    try:
        result = (run_model if p["mode"] == "model" else run_analysis)(a.id, p, c)
    except Exception as e:  # record the crash, then fail loudly
        set_state(a.id, status="crashed", error=f"{type(e).__name__}: {e}", **record)
        raise SystemExit(f"CRASHED: {type(e).__name__}: {e}\nFix experiment.py and run {a.id} again.") from e
    set_state(a.id, status="scored", error=None, seconds=round(time.time() - start, 1), **record, **result)
    if p["mode"] == "model":
        print(f"{a.id}: {c['metric']} {result['score']:.5f}, verdict {result['verdict']}")
        if "gain" in result:
            print(f"  vs {result['compared_to']}: gain {result['gain']:+.5f}, needed more than "
                  f"{max(result['noise'], p['kill_below']):.5f} (noise {result['noise']:.5f}, kill line {p['kill_below']})")
    else:
        print(f"{a.id}: {result['verdict']}. {result['summary']}")
    print(f"Next: `log {a.id} --lesson ...`")


def cmd_log(a):
    if get_state(a.id)["status"] != "scored":
        block(f"{a.id} has no new result to log.")
    if len(a.lesson.split()) < 4:
        block("say what was learned in a full sentence.")
    set_state(a.id, status="done", lesson=a.lesson)
    cmd_status(a)


def cmd_errors(a):
    """Rank segments by systematic error.

    High loss alone mostly finds rows that are hard for any model. A segment whose predictions are
    consistently too high or too low is signal the model is missing, so rank by bias over its standard error.
    """
    c = config()
    if not (EXP / a.id / "oof.csv").exists():
        block(f"{a.id} has no out-of-fold predictions.")
    train = read_table(c["train"])
    p = pred_values(pd.read_csv(EXP / a.id / "oof.csv").set_index(c["id"]).loc[train[c["id"]]])
    y = train[c["target"]]
    bias = None
    if c["prediction"] == "value":
        bias = y.to_numpy() - p
        loss = bias ** 2
    elif c["prediction"] == "label":
        loss = (y.to_numpy() != p).astype(float)
    else:
        classes = sorted(y.unique())
        code = y.map({k: i for i, k in enumerate(classes)}).to_numpy()
        right = p[np.arange(len(p)), code] if p.ndim == 2 else np.where(code == 1, p, 1 - p)
        loss = -np.log(np.clip(right, 1e-15, 1))
        if p.ndim == 1:
            bias = code - p
    overall = loss.mean()
    signal = loss - overall if bias is None else bias
    rows, spread = [], signal.std() or 1.0
    for col in train.columns.drop([c["id"], c["target"], *c["dropped_features"]]):
        x = train[col]
        if pd.api.types.is_numeric_dtype(x) and x.nunique() > 10:
            seg = pd.qcut(x, 5, duplicates="drop").astype(str)
        else:
            seg = x.astype(str).where(x.isin(x.value_counts().index[:10]) | x.isna(), "(other)")
        for name, g in pd.DataFrame({"loss": loss, "signal": signal}).groupby(seg.to_numpy()):
            rows.append((col, name, len(g), g.loss.mean(), g.signal.mean(), g.signal.mean() * np.sqrt(len(g)) / spread))
    t = pd.DataFrame(rows, columns=["column", "segment", "rows", "loss", "error", "z"])
    t = t.sort_values("z", ascending=False, key=abs if bias is not None else None)
    meaning = "actual minus predicted" if bias is not None else "loss above average"
    lines = [f"# Where {a.id} is wrong", "", f"Average loss {overall:.5f}. Error is {meaning}. With {len(t)} segments, |z| under 3 is likely chance.",
             "", "| column | segment | rows | loss | error | z |", "|---|---|---|---|---|---|"]
    lines += [f"| {r.column} | {r.segment} | {r.rows} | {r.loss:.4f} | {r.error:+.4f} | {r.z:+.1f} |" for r in t.head(20).itertuples()]
    (EXP / a.id / "errors.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:16]))


def cmd_review(a):
    text = Path(a.file).read_text(encoding="utf-8")
    if stall_count() < STALL_LIMIT:
        block("no review is due.")
    if len(text.split()) < 10:
        block("the review should say where the model or analysis fails and what that suggests.")
    best = best_model()
    if best and not (EXP / best / "errors.md").exists():
        block(f"run `errors {best}` first and base the review on it.")
    after = [e for e, _, s in experiments() if s["status"] == "done"][-1]
    (REVIEWS / f"after_{after}.md").write_text(text, encoding="utf-8")
    write_json(REVIEWS / f"after_{after}.json", {"after": after, "at": now(), "best": best})
    print("Review saved. The next proposal must build on it.")


def cmd_status(a):
    c, best = config(), best_model()
    print(f"{c['name']}: {c['question'] or c['metric'] + ', ' + c['direction']}")
    if best:
        print(f"Best: {best}, {c['metric']} {get_state(best)['score']:.5f}")
    print(f"Straight experiments without a usable result: {stall_count()} of {STALL_LIMIT}")
    for eid, p, s in experiments():
        gain = f" {s['gain']:+.5f}" if "gain" in s else ""
        print(f"  {eid} {s.get('verdict') or s['status']:12}{gain}  {p['change']}")
        if s.get("lesson"):
            print(f"       lesson: {s['lesson']}")
    print("Repeated scoring on the same folds slowly overfits them. Treat small late gains with suspicion."
          if len(list(EXP.glob("E*"))) >= 20 else "")


def edit_features(a, allow):
    c = config()
    if a.column not in read_table(c["train"]).columns:
        block(f"there is no column '{a.column}'.")
    if allow:
        c["allowed_features"][a.column] = a.reason
    else:
        c["dropped_features"].append(a.column)
        c["suspicious"] = [x for x in c["suspicious"] if x != a.column]
    write_json(CONFIG, c)


def check_submission(path, c):
    ref, s = read_table(c["sample_submission"]), pd.read_csv(path)
    ids = ref.columns[0]
    if list(s.columns) != list(ref.columns):
        block(f"submission columns are {list(s.columns)}, expected {list(ref.columns)}.")
    if len(s) != len(ref) or not (s[ids].to_numpy() == ref[ids].to_numpy()).all():
        block("submission ids don't match the sample submission, in the same order.")
    if s.isna().any().any():
        block("submission has missing values.")
    if c["prediction"] == "proba" and not s[ref.columns[1:]].apply(lambda x: x.between(0, 1)).all().all():
        block("submission probabilities must be between 0 and 1.")
    mark_checked(path)
    print(f"{path}: {len(s)} rows, format matches the sample submission.")


def cmd_check_submission(a):
    check_submission(a.file, config())


def cmd_submission(a):
    c = config()
    if get_state(a.id)["status"] != "done":
        block(f"{a.id} is not logged yet.")
    if not c.get("sample_submission"):
        block("this project has no sample submission.")
    ref = read_table(c["sample_submission"])
    preds = pd.read_csv(EXP / a.id / "test.csv").set_index(c["id"])
    if set(preds.index) != set(ref.iloc[:, 0]):
        block("test ids and sample submission ids differ.")
    preds = preds.loc[ref.iloc[:, 0]]
    preds.columns = [x.removeprefix("pred_") for x in preds.columns]
    if len(ref.columns) == 2:
        out = ref.copy()
        out[ref.columns[1]] = preds.iloc[:, 0].to_numpy()
    elif set(preds.columns) == set(ref.columns[1:]):
        out = pd.concat([ref.iloc[:, [0]], preds[list(ref.columns[1:])].reset_index(drop=True)], axis=1)
    else:
        block(f"can't map predictions {list(preds.columns)} to columns {list(ref.columns[1:])}. Build the file yourself, then `check-submission`.")
    path = EXP / a.id / "submission.csv"
    out.to_csv(path, index=False)
    check_submission(path, c)


def cmd_record_submission(a):
    path = EXP / "submissions.csv"
    row = pd.DataFrame([{"id": a.id, "at": now(), "cv": get_state(a.id).get("score"), "public_score": a.public_score}])
    row.to_csv(path, mode="a", header=not path.exists(), index=False)
    print(pd.read_csv(path).to_string(index=False))


def cmd_check_notebook(a):
    """Run the notebook in an empty folder and compare its submission with the experiment's."""
    import nbformat
    from nbclient import NotebookClient
    c, nb = config(), nbformat.read(a.file, as_version=4)
    if not any(x.cell_type == "markdown" for x in nb.cells):
        block("the notebook has no markdown explanations.")
    for cell in (x for x in nb.cells if x.cell_type == "code"):
        code = "\n".join("" if re.match(r"\s*[%!]", line) else line for line in cell.source.splitlines())
        for node in ast.walk(ast.parse(code)):
            names = [n.name for n in node.names] if isinstance(node, ast.Import) else [node.module or ""] if isinstance(node, ast.ImportFrom) else []
            if any(n.split(".")[0] in ("explab", "experiment", "experiments", "metric") for n in names):
                block("the notebook imports project code. Copy the code in so it is self-contained.")
    os.environ["DATA_DIR"] = str(Path(c["data_dir"]).resolve())
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        NotebookClient(nb, timeout=None, kernel_name="python3", resources={"metadata": {"path": tmp}}).execute()
        if a.experiment:
            out = Path(tmp) / "submission.csv"
            if not out.exists():
                block("the notebook did not write submission.csv.")
            check_submission(out, c)
            got, want = pd.read_csv(out).iloc[:, 1:], pd.read_csv(EXP / a.experiment / "submission.csv").iloc[:, 1:]
            if c["prediction"] == "label":
                gap = float((got.to_numpy() != want.to_numpy()).mean())
            else:
                gap = float(np.abs(got.to_numpy() - want.to_numpy()).max())
            if gap > a.tolerance:
                block(f"the notebook does not reproduce {a.experiment}: largest difference {gap:.6g}, allowed {a.tolerance}.")
            print(f"Reproduces {a.experiment} (largest difference {gap:.3g}).")
    nbformat.write(nb, a.file)
    mark_checked(a.file)
    print(f"{a.file} ran top to bottom.")


def parser():
    ap = argparse.ArgumentParser(prog="explab", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add(name, fn, *args):
        q = sub.add_parser(name)
        for flags, kw in args:
            q.add_argument(flags, **kw)
        q.set_defaults(fn=fn)

    eid, text = ("id", {}), {"required": True}
    add("init", cmd_init, ("--kind", dict(required=True, choices=["kaggle", "analysis"])), ("--name", text), ("--slug", {}),
        ("--question", {}), ("--answered-when", {}), ("--data-dir", {}), ("--metric", {}),
        ("--direction", dict(choices=["maximize", "minimize"])), ("--prediction", dict(choices=["value", "proba", "label"])),
        ("--target", {}), ("--id", {}), ("--train", {}), ("--test", {}), ("--sample-submission", {}), ("--folds", {}),
        ("--fold-kind", dict(choices=["kfold", "stratified", "group"])), ("--group", {}),
        ("--n-folds", dict(type=int, default=5)), ("--seed", dict(type=int, default=42)))
    add("propose", cmd_propose, ("file", {}))
    add("approve", cmd_approve, eid, ("--note", text))
    add("abandon", cmd_abandon, eid, ("--reason", text))
    add("run", cmd_run, eid)
    add("log", cmd_log, eid, ("--lesson", text))
    add("errors", cmd_errors, eid)
    add("review", cmd_review, ("--file", text))
    add("status", cmd_status)
    add("allow-feature", lambda a: edit_features(a, True), ("column", {}), ("--reason", text))
    add("drop-feature", lambda a: edit_features(a, False), ("column", {}))
    add("submission", cmd_submission, eid)
    add("check-submission", cmd_check_submission, ("file", {}))
    add("record-submission", cmd_record_submission, eid, ("--public-score", dict(required=True, type=float)))
    add("check-notebook", cmd_check_notebook, ("file", {}), ("--experiment", {}), ("--tolerance", dict(type=float, default=1e-4)))
    return ap


def main(argv=None):
    a = parser().parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main(sys.argv[1:])
