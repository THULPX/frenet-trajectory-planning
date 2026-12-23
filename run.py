"""Curved road, moving traffic and unseen forecast errors. Units m, s."""

from pathlib import Path
import os, sys, time

os.chdir(Path(__file__).parent)
sys.path.insert(0, "upstream/commonroad-reactive-planner")
import numpy as np, pandas as pd
from commonroad_rp.polynomial_trajectory import QuinticTrajectory

R = 240.0


def xy(s, d):
    return np.stack([(R - d) * np.sin(s / R), R - (R - d) * np.cos(s / R)], -1)


def sd(x, y):
    return R * np.arctan2(x, R - y), R - np.hypot(x, R - y)


def quintic(t, a, b):
    p = QuinticTrajectory(0, float(t[-1]), np.array(a, dtype=float), np.array(b, dtype=float))
    return p.calc_position(*[t**k for k in range(1, 6)])


def candidates(t):
    T = t[-1]
    bank = []
    for v in np.arange(4, 19, 2):
        s = quintic(t, [0, 14, 0], [(14 + v) * T / 2, v, 0])
        for goal in np.arange(-3.6, 3.61, 0.6):
            d = quintic(t, [0, 0, 0], [goal, 0, 0])
            pos = xy(s, d)
            assert np.allclose(sd(*pos.T), [s, d])
            vel = np.gradient(pos, t, axis=0, edge_order=2)
            acc = np.gradient(vel, t, axis=0, edge_order=2)
            jerk = np.gradient(acc, t, axis=0, edge_order=2)
            speed = np.linalg.norm(vel, axis=1)
            curvature = abs(vel[:, 0] * acc[:, 1] - vel[:, 1] * acc[:, 0]) / speed**3
            if (
                np.max(abs(d)) > 4.35
                or speed.max() > 19
                or np.linalg.norm(acc, axis=1).max() > 4
                or curvature.max() > 0.12
            ):
                continue
            smooth = np.sqrt((jerk**2).sum(1).mean())
            cost = 0.25 * (v - 16) ** 2 + goal**2 * 0.45 + 0.4 * smooth
            bank.append((cost, goal, v, smooth, s[-1], pos))
    return bank


def main():
    rng = np.random.default_rng(145)
    t = np.linspace(0, 5, 101)
    bank = candidates(t)
    print("valid", len(bank))
    pos = np.stack([k[-1] for k in bank])
    costs = np.array([k[0] for k in bank])
    rows = []
    traces = []
    # One circular footprint per vehicle.
    limit = 4.6
    for case in range(240):
        s0 = np.array([rng.uniform(18, 39), rng.uniform(8, 40), rng.uniform(8, 40)])[:, None]
        v0 = np.array([rng.uniform(7, 12), rng.uniform(9, 16), rng.uniform(9, 16)])[:, None]
        d0 = np.array([rng.uniform(-0.6, 0.6), 3.6, -3.6])[:, None]
        s = s0 + v0 * t
        pred = xy(s, d0)
        actual = xy(s + rng.normal(0, 0.55, (3, 1)) * t, d0 + rng.normal(0, 0.16, (3, 1)) * t)
        start = time.perf_counter()
        margin = np.sqrt(((pos[:, None] - pred) ** 2).sum(-1)).min(1) - limit
        common_ms = (time.perf_counter() - start) * 1000
        picks = []
        for mode in ["nominal", "risk"]:
            start = time.perf_counter()
            gap = margin if mode == "nominal" else margin - 0.48 * t
            valid = gap.min(1) > 0
            obj = costs if mode == "nominal" else costs + 3 * np.exp(-gap.min(1) / 2)
            k = np.argmin(np.where(valid, obj, np.inf)) if valid.any() else None
            ms = common_ms + (time.perf_counter() - start) * 1000
            row = dict(
                case=case, mode=mode, planned=int(k is not None), ms=ms, candidates=int(valid.sum())
            )
            if k is not None:
                _, d, v, j, dist, p = bank[k]
                clear = np.sqrt(((p - actual) ** 2).sum(-1)).min() - limit
                row.update(
                    collision=int(clear <= 0),
                    clearance=clear,
                    progress=dist,
                    jerk=j,
                    lateral=d,
                    speed=v,
                )
            picks.append(pos[k] if k is not None else np.full_like(pos[0], np.nan))
            rows.append(row)
        traces.append([*picks, *pred, *actual])
    np.savez_compressed("results/traces.npz", tracks=traces, t=t)
    df = pd.DataFrame(rows)
    df.to_csv("results/runs.csv", index=False)
    print(df.groupby("mode").mean().T)
    common = df.groupby("case").planned.sum().eq(2)
    both = df[df.case.isin(common[common].index)]
    print("paired", len(both) // 2, both.groupby("mode").mean().T)


if __name__ == "__main__":
    main()
