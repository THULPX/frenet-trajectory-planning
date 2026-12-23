from pathlib import Path
import os, numpy as np, pandas as pd

os.chdir(Path(__file__).resolve().parent)
out = Path("results_v2")


def read(name="runs"):
    return pd.read_csv(out / (name + ".csv"))


def save(df, name):
    print(name, df.to_string())
    df.to_csv(out / (name + ".csv"))


a = read()
assert len(a) == 2160
for seed, part in a.groupby("seed"):
    z = np.load(out / f"{seed}.npz")["tracks"]
    assert z.shape == (240, 9, 101, 2)
    for r in part.itertuples():
        p = z[r.case, ["nominal", "risk", "robust"].index(r.mode)]
        assert r.planned == np.isfinite(p).all()
        if r.planned:
            gap = np.linalg.norm(p - z[r.case, 6:], axis=-1).min() - 4.6
            assert np.isclose(gap, r.clearance) and (gap <= 0) == r.collision


def agg(x):
    return x.agg(
        planned=("planned", "sum"),
        collisions=("collision", "sum"),
        rate=("collision", "mean"),
        progress=("progress", "mean"),
        jerk=("jerk", "mean"),
        fallback=("fallback", "sum"),
    )


save(agg(a.groupby("mode")), "summary")
save(agg(a[a.groupby(["seed", "case"]).planned.transform("sum") == 3].groupby("mode")), "paired")
save(agg(a.groupby(["seed", "mode"])), "by_seed")
