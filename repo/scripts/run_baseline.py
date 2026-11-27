"""Run the historical-mean baseline: CV -> OOF, final fit -> test preds + submission, registry line."""
import hashlib, subprocess, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import baseline, cv

NAME = "baseline_hist_mean"
tr = pd.read_csv("data/raw/train.csv"); te = pd.read_csv("data/raw/test.csv")
oof, scores = [], {}
for f in cv.FOLDS:
    t, v = cv.split(tr, f)
    p = baseline.predict(baseline.fit(t, cv.FOLDS[f]["origin"]), v)
    scores[f] = cv.fold_scores(v, p, f)
    oof.append(pd.DataFrame({"id": v["id"].values, "fold": f, "pred": p}))
    print(f, {k: round(x, 4) for k, x in scores[f].items()})
s = cv.summary(scores); print("summary", round(s, 4))
pd.concat(oof).to_parquet(f"artifacts/oof/{NAME}.parquet", index=False)
p = baseline.predict(baseline.fit(tr, cv.FINAL_ORIGIN), te)
pd.DataFrame({"id": te["id"], "pred": p}).to_parquet(f"artifacts/test/{NAME}.parquet", index=False)
pd.DataFrame({"id": te["id"], "occupancy": p}).to_csv("artifacts/submissions/sub_baseline.csv", index=False)
sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
ch = hashlib.md5(Path(baseline.__file__).read_bytes()).hexdigest()[:8]
with open("experiments/registry.csv", "a") as fh:
    fh.write(f"{NAME},{sha},{ch},{scores['A']['all']:.5f},{scores['B']['all']:.5f},{scores['C']['all']:.5f},{s:.5f},mean per train_n x segment_order x dow\n")
