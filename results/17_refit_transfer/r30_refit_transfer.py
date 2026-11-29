"""Check R30 (plan section 7s, written 28 Nov 2026; POST HOC): refitted external transfer of the fixed TCGA lung probes.

For each of 1000 replicates: class-stratified bootstrap of the 104 TCGA lung patients, the probe refitted with the
paper's settings (notebook 08 fit_apply: StandardScaler + LogisticRegression(C=1, balanced, max_iter=5000), log-odds),
scored on every target patient (refit-only AUC), and on an independent class-stratified bootstrap of the target
patients (joint AUC). Targets with locally stored native-geometry embeddings: CPTAC lung and NSCLC Radiogenomics.
Usage (from this folder): python r30_refit_transfer.py [B]"""
import datetime, hashlib, json, platform, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from joblib import Parallel, delayed
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
R = HERE.parent
PLAN = R.parent / "protocol" / "analysis_plan_7s.md"
B = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
SEED = 2026
LR_PARAMS = dict(C=1.0, class_weight="balanced", max_iter=5000)
PROBES = [("ctfm", "image", "original"), ("ctfm", "background", "background"),
          ("merlin", "image", "original"), ("merlin", "background", "background")]
TARGETS = {"CPTAC lung": ("08_transfer/real/transfer_scores.csv.gz", "lung: TCGA -> CPTAC", "08_transfer"),
           "NSCLC Radiogenomics": ("08_transfer/real/transfer_scores.csv.gz", "lung: TCGA -> NSCLC Radiogenomics",
                                   "07_screen_validation")}
PUBLISHED_PAIR = "lung: TCGA -> CPTAC"


def auc_binary(y, s):
    n1 = int(y.sum()); n0 = len(y) - n1
    r = rankdata(s)
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def fit_apply(Xa, ya, Xb):
    m = Pipeline([("scale", StandardScaler()), ("model", LogisticRegression(**LR_PARAMS))]).fit(Xa, ya)
    assert list(m.classes_) == [0, 1]
    return m.decision_function(Xb)


def emb(folder, keys, name):
    return np.vstack([np.load(R / folder / "cache" / "embeddings" / f"{k}.npz", allow_pickle=True)[name] for k in keys])


def strat(y, rng):
    return np.concatenate([rng.choice(np.flatnonzero(y == c), (y == c).sum(), replace=True) for c in (0, 1)])


def replicate(b, data):
    rng = np.random.default_rng([SEED, b])
    out = []
    for (enc, inp), (Xa, ya, targets) in data.items():
        ia = strat(ya, rng)
        for tname, (Xb, yb) in targets.items():
            s = fit_apply(Xa[ia], ya[ia], Xb)
            ib = strat(yb, rng)
            out.append({"b": b, "encoder": enc, "input": inp, "target": tname, "refit_auc": auc_binary(yb, s),
                        "joint_auc": auc_binary(yb[ib], s[ib]), "n_unique_source": len(np.unique(ia))})
    return out


def main():
    t0 = datetime.datetime.now(datetime.timezone.utc)
    scores = pd.read_csv(R / "08_transfer/real/transfer_scores.csv.gz")
    data, reference = {}, []
    for enc, inp, var in PROBES:
        src = scores[(scores.pair == PUBLISHED_PAIR) & (scores.encoder == enc) & (scores.input == inp)
                     & (scores.direction == "source internal (out of fold)")]
        Xa, ya = emb("05_image_check", src.key, f"{enc}__{var}"), src.label.to_numpy()
        assert len(ya) == 104
        targets = {}
        for tname, (f, pair, folder) in TARGETS.items():
            ext = scores[(scores.pair == pair) & (scores.encoder == enc) & (scores.input == inp)
                         & (scores.direction == "external")]
            Xb, yb = emb(folder, ext.key, f"{enc}__{var}"), ext.label.to_numpy()
            targets[tname] = (Xb, yb)
            reference.append({"encoder": enc, "input": inp, "target": tname,
                              "published_auc": auc_binary(yb, ext.score.to_numpy()),
                              "refit_all_104_stored_embeddings": auc_binary(yb, fit_apply(Xa, ya, Xb))})
        data[(enc, inp)] = (Xa, ya, targets)
    rows = [r for chunk in Parallel(n_jobs=-1)(delayed(replicate)(b, data) for b in range(1, B + 1)) for r in chunk]
    rep = pd.DataFrame(rows)
    rep.to_csv(HERE / "r30_replicates.csv.gz", index=False)
    summ = []
    for (enc, inp, tname), g in rep.groupby(["encoder", "input", "target"]):
        q = lambda col, p: float(np.percentile(g[col], p))
        summ.append({"encoder": enc, "input": inp, "target": tname, "replicates": len(g),
                     "refit_median": q("refit_auc", 50), "refit_p2.5": q("refit_auc", 2.5),
                     "refit_p97.5": q("refit_auc", 97.5), "share_refit_above_0.5": float((g.refit_auc > 0.5).mean()),
                     "joint_p2.5": q("joint_auc", 2.5), "joint_median": q("joint_auc", 50),
                     "joint_p97.5": q("joint_auc", 97.5),
                     "robust_to_refitting": bool(q("joint_auc", 2.5) > 0.5) if tname == "CPTAC lung" else None,
                     "mean_unique_source": float(g.n_unique_source.mean())})
    out = pd.DataFrame(summ).merge(pd.DataFrame(reference), on=["encoder", "input", "target"])
    out.to_csv(HERE / "r30_refit_transfer.csv", index=False)
    t1 = datetime.datetime.now(datetime.timezone.utc)
    record = {"check": "R30", "plan": "protocol/analysis_plan_7s.md",
              "plan_sha256": hashlib.sha256(PLAN.read_bytes()).hexdigest(),
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "replicates": B, "seed": SEED, "start_utc": t0.isoformat(), "end_utc": t1.isoformat(),
              "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
              "sklearn": sklearn.__version__, "pandas": pd.__version__}
    (HERE / "run_record.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    pd.set_option("display.width", 250)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
