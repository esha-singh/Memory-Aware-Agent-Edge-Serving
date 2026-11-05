"""Arrival burstiness and token-length statistics from a BurstGPT CSV."""
import json
import sys

import numpy as np
import pandas as pd

df = pd.read_csv(sys.argv[1])
df.columns = [c.strip() for c in df.columns]
conv = df[df["Log Type"].str.contains("Conversation", na=False)].copy()
conv = conv[(conv["Request tokens"] > 0) & (conv["Response tokens"] > 0)]
ts = conv["Timestamp"].to_numpy(float)
ts.sort()
per_min = np.bincount(((ts - ts[0]) // 60).astype(int))
per_min = per_min[per_min > 0]
gaps = np.diff(ts)
gaps = gaps[gaps >= 0]


def q(a, ps=(50, 90, 99)):
    a = np.asarray(a, float)
    return {f"p{p}": round(float(np.percentile(a, p)), 1) for p in ps} | {"mean": round(float(a.mean()), 1)}


def lognormal_fit(a):
    a = np.log(np.asarray(a, float).clip(1))
    return {"median": int(np.exp(a.mean())), "sigma": round(float(a.std()), 2)}


out = {
    "source": "BurstGPT_1.csv (v2.0), Conversation log rows",
    "rows": int(len(conv)),
    "span_hours": round((ts[-1] - ts[0]) / 3600, 1),
    "requests_per_min": q(per_min) | {"max": int(per_min.max()), "cv": round(float(per_min.std() / per_min.mean()), 2)},
    "inter_arrival_s": q(gaps) | {"cv": round(float(gaps.std() / gaps.mean()), 2), "poisson_cv": 1.0},
    "request_tokens": q(conv["Request tokens"]) | {"lognormal": lognormal_fit(conv["Request tokens"])},
    "response_tokens": q(conv["Response tokens"]) | {"lognormal": lognormal_fit(conv["Response tokens"])},
}
print(json.dumps(out, indent=1))
