"""Run CV for an alt model: python -m src.models.alt.run_cv <name> [key=val ...]; writes OOF/test/registry."""
import hashlib, importlib, json, subprocess, sys
import pandas as pd
from src.common import cv

def main():
    name, mod = sys.argv[1], sys.argv[2]
    kw = {k: json.loads(v) for k, v in (a.split("=", 1) for a in sys.argv[3:])}
    save = kw.pop("save", True)
    m = importlib.import_module(f"src.models.alt.{mod}")
    tr = pd.read_csv("data/raw/train.csv"); te = pd.read_csv("data/raw/test.csv")
    oof, sc, tt = [], {}, {}
    for f in cv.FOLDS:
        a, v = cv.split(tr, f)
        m.fit(a, cv.FOLDS[f]["origin"], **kw)
        p = m.predict(v)
        sc[f] = cv.fold_scores(v, p, f)
        tt[f] = cv.fold_scores_tt(v, p, f)
        oof.append(pd.DataFrame({"id": v["id"].to_numpy(), "fold": f, "pred": p}))
        print(f, {k: round(x, 5) for k, x in sc[f].items()})
    s = cv.summary(sc); print("summary", round(s, 5))
    stt = cv.summary(tt); print("summary_tt", round(stt, 5))
    if save:
        pd.concat(oof).to_parquet(f"artifacts/oof/{name}.parquet", index=False)
        m.fit(tr, cv.FINAL_ORIGIN, **kw)
        pd.DataFrame({"id": te["id"], "pred": m.predict(te)}).to_parquet(f"artifacts/test/{name}.parquet", index=False)
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
        h = hashlib.md5(json.dumps(kw, sort_keys=True).encode()).hexdigest()[:8]
        with open("experiments/registry.csv", "a") as fh:
            fh.write(f"{name},{sha},{h},{sc['A']['all']:.5f},{sc['B']['all']:.5f},{sc['C']['all']:.5f},{s:.5f},{mod} {json.dumps(kw).replace(',',';')} | tt A {tt['A']['all']:.5f} B {tt['B']['all']:.5f} C {tt['C']['all']:.5f} sum {stt:.5f}\n")

main()
