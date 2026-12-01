"""
Privacy-preserving short-term traffic prediction on METR-LA:
centralised vs federated (FedAvg) GRU, IID vs non-IID clients.

Usage:  python fl_traffic.py --data metr_la.npz \
            --locs graph_sensor_locations.csv --out results
        (add --quick for a fast smoke test)

Data: metr_la.npz holds 'speed' (T x N, mph, 0 = missing) and 'time'
(ns timestamps),
converted from the DCRNN metr-la.h5 file (Li et al., 2018).
"""

import argparse, json, os, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

# ------------------------------------------------------------------------ config
P_IN, P_OUT = 12, 12  # 60 min history -> next 60 min (5-min steps)
HORIZONS = {"15 min": 2, "30 min": 5, "60 min": 11}  # index into the 12 outputs
HIDDEN, BATCH, LR = 64, 1024, 1e-3
N_CLIENTS = 10


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--locs", required=True)
    p.add_argument("--out", default="results")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument(
        "--epochs", type=int, default=40
    )  # epochs (centralised/local) = rounds (FL)
    p.add_argument(
        "--samples", type=int, default=500_000
    )  # training windows drawn per epoch/round
    p.add_argument(
        "--train_days", type=int, default=0
    )  # >0: use only the last N days of the training period
    p.add_argument(
        "--setups", nargs="+", default=["central", "iid", "noniid", "local"]
    )
    p.add_argument("--quick", action="store_true")
    return p.parse_args()


# -------------------------------------------------------------------------- data
def load(path):
    d = np.load(path)
    speed = d["speed"].astype(np.float32)  # (T, N)
    tod = (
        pd.to_datetime(d["time"]).hour * 60 + pd.to_datetime(d["time"]).minute
    ).values / 1440.0
    return speed, tod.astype(np.float32)


def fill_inputs(speed, train_end):
    """Forward-fill missing (zero) readings per sensor for model INPUTS only.
    Leading gaps take the sensor's training mean. Targets keep zeros and are masked.
    """
    df = pd.DataFrame(np.where(speed == 0, np.nan, speed))
    df = df.ffill()
    train_mean = np.nanmean(
        np.where(speed[:train_end] == 0, np.nan, speed[:train_end]), axis=0
    )
    return df.fillna(pd.Series(train_mean)).values.astype(np.float32)


def splits(T):
    n_train, n_val = int(T * 0.7), int(T * 0.1)
    return n_train, n_train + n_val  # chronological 70/10/20


def window_ids(lo, hi):
    """Valid 'current time' indices t whose input [t-11..t] and
    target [t+1..t+12] both lie in [lo, hi)."""
    return np.arange(lo + P_IN - 1, hi - P_OUT)


def make_batch(x_in, y_raw, tod, ha, t_idx, n_idx, mean, std):
    rel_in = np.arange(-P_IN + 1, 1)
    rel_out = np.arange(1, P_OUT + 1)
    ti = t_idx[:, None] + rel_in  # (B, 12)
    to = t_idx[:, None] + rel_out
    xs = (x_in[ti, n_idx[:, None]] - mean) / std
    xt = tod[ti]
    X = np.stack([xs, xt], axis=-1)  # (B, 12, 2)
    Hf = (
        ha[to, n_idx[:, None]] - mean
    ) / std  # (B, 12) sensor's own weekly profile for target slots
    Y = y_raw[to, n_idx[:, None]]  # (B, 12) mph, 0 = missing
    return (
        torch.from_numpy(X),
        torch.from_numpy(Hf.astype(np.float32)),
        torch.from_numpy(Y),
    )


# ------------------------------------------------------------------------- model
class GRUForecaster(nn.Module):
    """One GRU layer shared across sensors. The GRU reads the last 12
    readings; the head combines its final hidden state with the sensor's own
    weekly profile for the 12 target slots and predicts the deviation from
    that profile (residual), so the output = profile + learned correction.
    """

    def __init__(self, hidden=HIDDEN):
        super().__init__()
        self.gru = nn.GRU(2, hidden, batch_first=True)
        self.head = nn.Linear(hidden + P_OUT, P_OUT)

    def forward(self, x, hf):
        out, _ = self.gru(x)
        return hf + self.head(torch.cat([out[:, -1], hf], dim=1))


def masked_mae_loss(pred_mph, y):
    m = (y > 0).float()
    return (torch.abs(pred_mph - y) * m).sum() / m.sum().clamp(min=1)


def n_params(model):
    return sum(p.numel() for p in model.parameters())


# ---------------------------------------------------------------------- training
def train_steps(model, pairs, ctx, rng, steps_samples):
    """One pass of `steps_samples` windows drawn from `pairs` (array of (t, n))."""
    x_in, y_raw, tod, ha, mean, std = ctx
    opt = torch.optim.Adam(
        model.parameters(), lr=LR
    )  # fresh optimiser (standard for FedAvg clients)
    model.train()
    take = pairs[
        rng.choice(len(pairs), size=min(steps_samples, len(pairs)), replace=False)
    ]
    for i in range(0, len(take), BATCH):
        b = take[i : i + BATCH]
        X, Hf, Y = make_batch(x_in, y_raw, tod, ha, b[:, 0], b[:, 1], mean, std)
        loss = masked_mae_loss(model(X, Hf) * std + mean, Y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return len(take)


@torch.no_grad()
def predict(model, pairs, ctx):
    x_in, y_raw, tod, ha, mean, std = ctx
    model.eval()
    P, Ys = [], []
    for i in range(0, len(pairs), 8192):
        b = pairs[i : i + 8192]
        X, Hf, Y = make_batch(x_in, y_raw, tod, ha, b[:, 0], b[:, 1], mean, std)
        P.append((model(X, Hf) * std + mean).numpy())
        Ys.append(Y.numpy())
    return np.concatenate(P), np.concatenate(Ys)


def metrics(pred, y):
    out = {}
    for name, h in HORIZONS.items():
        p, t = pred[:, h], y[:, h]
        m = t > 0
        e = p[m] - t[m]
        out[name] = {
            "MAE": float(np.abs(e).mean()),
            "RMSE": float(np.sqrt((e**2).mean())),
            "MAPE": float((np.abs(e) / t[m]).mean() * 100),
        }
    return out


def val_score(pred, y):
    """Model-selection score: masked MAE averaged over all 12 forecast
    steps (5 to 60 minutes)."""
    m = y > 0
    return float(np.abs(pred[m] - y[m]).mean())


def fedavg(states, weights):
    w = np.asarray(weights, dtype=np.float64)
    w = w / w.sum()
    return {k: sum(wi * s[k] for wi, s in zip(w, states)) for k in states[0]}


# -------------------------------------------------------------------- partitions
def partition(kind, n_sensors, locs, seed):
    rng = np.random.default_rng(seed)
    if kind == "iid":  # random, equal-sized groups
        perm = rng.permutation(n_sensors)
        return [np.sort(g) for g in np.array_split(perm, N_CLIENTS)]
    # non-IID: geographic k-means on (lat, lon)
    # -> unequal, spatially coherent clients
    from sklearn.cluster import KMeans

    lab = KMeans(N_CLIENTS, n_init=10, random_state=0).fit_predict(locs)
    return [np.where(lab == c)[0] for c in range(N_CLIENTS)]


def pairs_for(t_ids, sensors):
    tt, nn_ = np.meshgrid(t_ids, sensors, indexing="ij")
    return np.stack([tt.ravel(), nn_.ravel()], 1)


# -------------------------------------------------------------------- experiment
def ha_table(y_raw, tod_idx_week, train_end):
    """Per-sensor mean speed for each 5-min slot of the week, from that
    sensor's training data only. Each column uses only one sensor's data, so
    in a federation each client can compute its own.
    """
    T, N = y_raw.shape
    table = np.zeros((7 * 288, N), np.float32)
    tr = y_raw[:train_end]
    slots = tod_idx_week[:train_end]
    sensor_mean = np.nanmean(np.where(tr == 0, np.nan, tr), axis=0)
    for s in range(7 * 288):
        rows = np.where(tr[slots == s] == 0, np.nan, tr[slots == s])
        col = np.nanmean(rows, axis=0)
        table[s] = np.where(np.isnan(col), sensor_mean, col)
    return table


def historical_average(table, tod_idx_week, y_raw, test_pairs):
    t, n = test_pairs[:, 0], test_pairs[:, 1]
    to = t[:, None] + np.arange(1, P_OUT + 1)
    pred = table[tod_idx_week[to], n[:, None]]
    return pred, y_raw[to, n[:, None]]


def main():
    a = get_args()
    if a.quick:
        a.epochs, a.samples, a.seeds = 2, 20_000, [0]
    os.makedirs(a.out, exist_ok=True)
    torch.set_num_threads(os.cpu_count() or 2)

    speed, tod = load(a.data)
    T, N = speed.shape
    train_end, val_end = splits(T)
    train_start = (
        max(0, train_end - a.train_days * 288) if a.train_days else 0
    )  # limited-history scenario
    x_in = fill_inputs(speed, train_end)
    tr_vals = speed[train_start:train_end][speed[train_start:train_end] > 0]
    mean, std = float(tr_vals.mean()), float(
        tr_vals.std()
    )  # scaler fitted on training data only
    times = pd.to_datetime(np.load(a.data)["time"])
    week_slot = (times.dayofweek * 288 + times.hour * 12 + times.minute // 5).values
    table = ha_table(
        speed[train_start:], week_slot[train_start:], train_end - train_start
    )  # per-sensor weekly profile (training data only)
    ha_full = table[week_slot]  # (T, N) profile value at every time step
    ctx = (x_in, speed, tod, ha_full, mean, std)

    locs = pd.read_csv(a.locs)[["latitude", "longitude"]].values

    t_tr, t_va, t_te = (
        window_ids(train_start, train_end),
        window_ids(train_end, val_end),
        window_ids(val_end, T),
    )
    all_s = np.arange(N)
    test_pairs = pairs_for(t_te, all_s)
    val_pairs = pairs_for(
        t_va[::3], all_s
    )  # every 3rd window keeps validation fast

    info = {
        "T": T,
        "N": N,
        "train_steps": int(train_end),
        "val_steps": int(val_end - train_end),
        "test_steps": int(T - val_end),
        "missing_pct": float((speed == 0).mean() * 100),
        "scaler_mean": mean,
        "scaler_std": std,
        "params": n_params(GRUForecaster()),
        "test_windows": int(len(test_pairs)),
        "train_start": int(train_start),
        "train_windows": int(len(t_tr) * N),
        "start": str(times[0]),
        "end": str(times[-1]),
    }
    print(json.dumps(info, indent=1))

    results, curves, clients_info, per_sensor = [], {}, {}, {}

    # Historical average baseline (deterministic)
    p, y = historical_average(table, week_slot, speed, test_pairs)
    results.append(
        {
            "method": "Historical average",
            "seed": 0,
            "metrics": metrics(p, y),
            "train_s": 0.0,
            "comm_MB": 0.0,
        }
    )

    pbytes = info["params"] * 4
    for seed in a.seeds:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)

        # ---- centralised
        if "central" in a.setups:
            m = GRUForecaster()
            best, best_state, curve = 1e9, None, []
            tr_pairs = pairs_for(t_tr, all_s)
            t0 = time.time()
            for ep in range(a.epochs):
                train_steps(m, tr_pairs, ctx, rng, a.samples)
                v = val_score(*predict(m, val_pairs, ctx))
                curve.append(v)
                if v < best:
                    best, best_state = v, {
                        k: x.clone() for k, x in m.state_dict().items()
                    }
            m.load_state_dict(best_state)
            el = time.time() - t0
            pr, yy = predict(m, test_pairs, ctx)
            results.append(
                {
                    "method": "Centralised GRU",
                    "seed": seed,
                    "metrics": metrics(pr, yy),
                    "train_s": el,
                    "comm_MB": float((train_end - train_start) * N * 4 / 1e6),
                }
            )  # raw training data uploaded once
            curves[f"Centralised GRU|{seed}"] = curve
            per_sensor[f"Centralised GRU|{seed}"] = np.abs(
                np.where(yy[:, 11] > 0, pr[:, 11] - yy[:, 11], np.nan)
            ).reshape(len(t_te), N)
            print(
                f"seed {seed} centralised done {el:.0f}s",
                results[-1]["metrics"]["60 min"],
            )

        for kind in [
            k
            for k in ["iid", "noniid"]
            if k in a.setups or (k == "noniid" and "local" in a.setups)
        ]:
            groups = partition(kind, N, locs, seed)
            sizes = [len(g) for g in groups]
            if kind not in clients_info:
                clients_info[kind] = [
                    {
                        "client": i,
                        "sensors": int(len(g)),
                        "mean_speed": float(
                            speed[:train_end, g][speed[:train_end, g] > 0].mean()
                        ),
                        "std_speed": float(
                            speed[:train_end, g][speed[:train_end, g] > 0].std()
                        ),
                    }
                    for i, g in enumerate(groups)
                ]
            cpairs = [pairs_for(t_tr, g) for g in groups]
            share = [max(1, int(a.samples * s / N)) for s in sizes]
            label = "FedAvg GRU (IID)" if kind == "iid" else "FedAvg GRU (non-IID)"

            # ---- FedAvg: every client trains one local pass per round;
            #      the server averages the weights by sample count
            if kind in a.setups:
                glob = GRUForecaster()
                best, best_state, curve = 1e9, None, []
                t0 = time.time()
                for rnd in range(a.epochs):
                    states, w = [], []
                    for g, cp, sh in zip(groups, cpairs, share):
                        local = GRUForecaster()
                        local.load_state_dict(glob.state_dict())
                        w.append(train_steps(local, cp, ctx, rng, sh))
                        states.append(
                            {
                                k: x.detach().clone()
                                for k, x in local.state_dict().items()
                            }
                        )
                    glob.load_state_dict(fedavg(states, w))
                    v = val_score(*predict(glob, val_pairs, ctx))
                    curve.append(v)
                    if v < best:
                        best, best_state = v, {
                            k: x.clone() for k, x in glob.state_dict().items()
                        }
                glob.load_state_dict(best_state)
                el = time.time() - t0
                pr, yy = predict(glob, test_pairs, ctx)
                results.append(
                    {
                        "method": label,
                        "seed": seed,
                        "metrics": metrics(pr, yy),
                        "train_s": el,
                        "comm_MB": float(2 * N_CLIENTS * a.epochs * pbytes / 1e6),
                    }
                )  # down + up each round
                curves[f"{label}|{seed}"] = curve
                per_sensor[f"{label}|{seed}"] = np.abs(
                    np.where(yy[:, 11] > 0, pr[:, 11] - yy[:, 11], np.nan)
                ).reshape(len(t_te), N)
                print(
                    f"seed {seed} {label} done {el:.0f}s",
                    results[-1]["metrics"]["60 min"],
                )

            # ---- local only (no collaboration), non-IID clients only
            if kind == "noniid" and "local" in a.setups:
                t0 = time.time()
                P_all = np.zeros((len(test_pairs), P_OUT), np.float32)
                Y_all = np.zeros_like(P_all)
                for g, cp, sh in zip(groups, cpairs, share):
                    lm = GRUForecaster()
                    best, bs = 1e9, None
                    vp = pairs_for(t_va[::3], g)
                    tp_idx = np.isin(test_pairs[:, 1], g)
                    for ep in range(a.epochs):
                        train_steps(lm, cp, ctx, rng, sh)
                        v = val_score(*predict(lm, vp, ctx))
                        if v < best:
                            best, bs = v, {
                                k: x.clone() for k, x in lm.state_dict().items()
                            }
                    lm.load_state_dict(bs)
                    P_all[tp_idx], Y_all[tp_idx] = predict(
                        lm, test_pairs[tp_idx], ctx
                    )
                el = time.time() - t0
                results.append(
                    {
                        "method": "Local-only GRU (non-IID)",
                        "seed": seed,
                        "metrics": metrics(P_all, Y_all),
                        "train_s": el,
                        "comm_MB": 0.0,
                    }
                )
                per_sensor[f"Local-only GRU (non-IID)|{seed}"] = np.abs(
                    np.where(Y_all[:, 11] > 0, P_all[:, 11] - Y_all[:, 11], np.nan)
                ).reshape(len(t_te), N)
                print(
                    f"seed {seed} local-only done {el:.0f}s",
                    results[-1]["metrics"]["60 min"],
                )

            clients_info[kind + "_groups"] = [g.tolist() for g in groups]

        json.dump(
            {
                "info": info,
                "results": results,
                "curves": curves,
                "clients": clients_info,
            },
            open(os.path.join(a.out, "results.json"), "w"),
            indent=1,
        )
        np.savez_compressed(
            os.path.join(a.out, "per_sensor_abs_err_60min.npz"),
            **{
                k.replace("|", "__"): np.nanmean(v, axis=0)
                for k, v in per_sensor.items()
            },
        )
    print("done")


if __name__ == "__main__":
    main()
