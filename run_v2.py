"""Anisotropic velocity uncertainty and a supplementary early braking bank."""

from run import *

out = Path("results_v2")
out.mkdir(exist_ok=True)


def early(t):
    T = t[-1]
    bank = []
    for v in np.arange(3, 15, 1):
        s = quintic(t, [0, 14, 0], [(14 + v) * T / 2 - min(4.0, (14 - v) * 0.55), v, 0])
        for goal in np.arange(-3.6, 3.61, 0.9):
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


def choose(pos, meta, n, t, pred):
    # All three methods see only extrapolated positions, never the simulated future.
    delta = pos[:, None] - pred
    dist = np.linalg.norm(delta, axis=-1)
    gaps = dist - 4.6
    m = gaps.min((1, 2))
    p = (gaps - 0.48 * t).min((1, 2))
    c, d, v, j, s = meta.T

    def pick(mask, cost):
        return int(np.argmin(np.where(mask, cost, np.inf))) if mask.any() else -1

    nominal = pick(m[:n] > 0, c[:n])
    risk = pick(p[:n] > 0, c[:n] + 3 * np.exp(-p[:n] / 2))
    theta = sd(*pred.transpose(2, 0, 1))[0] / R
    radial = (delta[:, :, :, 0] * np.cos(theta) + delta[:, :, :, 1] * np.sin(theta)) / np.maximum(
        dist, 0.001
    )
    sigma = np.sqrt(0.16**2 + (0.55**2 - 0.16**2) * radial**2)
    z = (gaps / (sigma * t + 0.08)).min((1, 2))
    # Disallow predicted collisions. If 2.05 sigma is not feasible, pick the largest reserve.
    safe = (z >= 2.05) & (m > 0)
    score = (
        0.04 * (v - 16) ** 2 + 0.05 * (80 - s) + 0.6 * d * d + 2 * j + 2 * np.exp(-z.clip(0, 10))
    )
    opt = pick(safe, score) if safe.any() else pick(m > 0, -z)
    return [nominal, risk, opt], not safe.any()


def main():
    t = np.linspace(0, 5, 101)
    normal = candidates(t)
    bank = normal + early(t)
    print("bank", len(normal), len(bank))
    pos = np.stack([k[-1] for k in bank])
    meta = np.array([k[:-1] for k in bank])
    rows = []
    for seed in [145, 146, 147]:
        rng = np.random.default_rng(seed)
        tracks = []
        for case in range(240):
            s0 = np.array([rng.uniform(18, 39), rng.uniform(8, 40), rng.uniform(8, 40)])[:, None]
            v0 = np.array([rng.uniform(7, 12), rng.uniform(9, 16), rng.uniform(9, 16)])[:, None]
            d0 = np.array([rng.uniform(-0.6, 0.6), 3.6, -3.6])[:, None]
            s = s0 + v0 * t
            pred = xy(s, d0)
            ids, fallback = choose(pos, meta, len(normal), t, pred)
            actual = xy(s + rng.normal(0, 0.55, (3, 1)) * t, d0 + rng.normal(0, 0.16, (3, 1)) * t)
            pts = []
            for mode, k in zip(["nominal", "risk", "robust"], ids):
                row = dict(
                    seed=seed,
                    case=case,
                    mode=mode,
                    index=k,
                    planned=int(k >= 0),
                    fallback=int(mode == "robust" and fallback),
                )
                if k >= 0:
                    _, d, v, j, dist, p = bank[k]
                    clear = np.linalg.norm(p - actual, axis=-1).min() - 4.6
                    row.update(
                        collision=int(clear <= 0),
                        clearance=clear,
                        progress=dist,
                        jerk=j,
                        lateral=d,
                        speed=v,
                    )
                pts.append(pos[k] if k >= 0 else np.full_like(pos[0], np.nan))
                rows.append(row)
            tracks.append([*pts, *pred, *actual])
        np.savez_compressed(out / f"{seed}.npz", tracks=tracks, t=t)
        print(seed, pd.DataFrame(rows[-720:]).groupby("mode").mean().to_string())
    pd.DataFrame(rows).to_csv(out / "runs.csv", index=False)


if __name__ == "__main__":
    main()
