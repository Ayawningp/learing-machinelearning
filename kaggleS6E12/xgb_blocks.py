"""glm_boost_xgb's trees on the GPU, trained in blocks (used by weak_ablation.py and smoothing_test.py)."""
import xgboost as xgb
from sklearn.metrics import roc_auc_score

PARAMS = dict(objective='binary:logistic', learning_rate=0.03, max_depth=3, subsample=0.8, colsample_bytree=0.5, min_child_weight=5,
              reg_lambda=1.0, max_bin=256, tree_method='hist', device='cuda', eval_metric='auc')


def boost(D, E, za, zv, target, s, block=100, patience=200):
    """XGBoost with early stopping from a starting score, in blocks of trees that each start from the previous block's score. The
    same model as one long run except for the random draws: with a starting score, xgboost slows down with every tree added."""
    best, best_at, done, gain, history = -1.0, -1, 0, {}, []
    while done - 1 - best_at < patience:
        D.set_info(base_margin=za); E.set_info(base_margin=zv); r = {}
        m = xgb.train({**PARAMS, 'seed': 100_000 * s + done}, D, block, evals=[(E, 'v')], evals_result=r, verbose_eval=False)
        new = r['v']['auc']; stop = False
        for i, v in enumerate(new):
            if v > best:
                best, best_at, stop = v, done + i, True
            elif done + i - best_at >= patience:
                break
        if stop:
            o = m.predict(E, output_margin=True, iteration_range=(0, best_at - done + 1))
        for c, q in m.get_score(importance_type='total_gain').items():
            gain[c] = gain.get(c, 0.0) + q
        za, zv = m.predict(D, output_margin=True), m.predict(E, output_margin=True); done += block
    assert abs(roc_auc_score(target, o) - best) < 2e-6, (roc_auc_score(target, o), best)
    return o, best_at + 1, gain
