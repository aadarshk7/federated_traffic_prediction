"""Summarise results.json: mean/std tables, gaps vs centralised,
Wilcoxon tests and client statistics."""

import json, sys
import numpy as np
from scipy.stats import wilcoxon

out = sys.argv[1] if len(sys.argv) > 1 else "results"
R = json.load(open(f"{out}/results.json"))
res = R["results"]
methods = [
    "Historical average",
    "Centralised GRU",
    "FedAvg GRU (IID)",
    "FedAvg GRU (non-IID)",
    "Local-only GRU (non-IID)",
]
H = ["15 min", "30 min", "60 min"]

summary = {}
print("== Mean (std) over seeds")
for m in methods:
    rows = [r for r in res if r["method"] == m]
    if not rows:
        continue
    summary[m] = {}
    line = f"{m:26s} n={len(rows)}"
    for h in H:
        for k in ["MAE", "RMSE", "MAPE"]:
            v = np.array([r["metrics"][h][k] for r in rows])
            summary[m][f"{h} {k}"] = (float(v.mean()), float(v.std()))
        mae, sd = summary[m][h + " MAE"]
        rmse = summary[m][h + " RMSE"][0]
        mape = summary[m][h + " MAPE"][0]
        line += f" | {h}: MAE {mae:.3f}±{sd:.3f} RMSE {rmse:.3f} MAPE {mape:.2f}"
    t = np.array([r["train_s"] for r in rows])
    c = rows[0]["comm_MB"]
    summary[m]["train_min"] = (float(t.mean() / 60), float(t.std() / 60))
    summary[m]["comm_MB"] = c
    print(line, f"| train {t.mean()/60:.1f} min | comm {c:.2f} MB")

print("\n== MAE gap vs centralised (%)")
for m in methods[2:]:
    if m not in summary:
        continue
    print(
        m,
        {
            h: round(
                100
                * (
                    summary[m][h + " MAE"][0]
                    / summary["Centralised GRU"][h + " MAE"][0]
                    - 1
                ),
                2,
            )
            for h in H
        },
    )
print(
    "HA vs centralised",
    {
        h: round(
            100
            * (
                summary["Historical average"][h + " MAE"][0]
                / summary["Centralised GRU"][h + " MAE"][0]
                - 1
            ),
            2,
        )
        for h in H
    },
)

print("\n== Wilcoxon on per-sensor 60-min MAE (mean over seeds)")
P = np.load(f"{out}/per_sensor_abs_err_60min.npz")


def per_sensor(m):
    ks = [k for k in P.files if k.startswith(m + "__")]
    return np.nanmean(np.stack([P[k] for k in ks]), axis=0) if ks else None


pairs = [
    ("Centralised GRU", "FedAvg GRU (IID)"),
    ("Centralised GRU", "FedAvg GRU (non-IID)"),
    ("FedAvg GRU (IID)", "FedAvg GRU (non-IID)"),
    ("FedAvg GRU (non-IID)", "Local-only GRU (non-IID)"),
]
tests = []
for a, b in pairs:
    x, y = per_sensor(a), per_sensor(b)
    if x is None or y is None:
        continue
    ok = ~np.isnan(x) & ~np.isnan(y)
    s = wilcoxon(x[ok], y[ok])
    better = int((y[ok] > x[ok]).sum())
    tests.append(
        {
            "a": a,
            "b": b,
            "n": int(ok.sum()),
            "median_diff": float(np.median(y[ok] - x[ok])),
            "p": float(s.pvalue),
            "a_better_sensors": better,
        }
    )
    print(
        f"{a} vs {b}: n={ok.sum()} median diff(b-a)={np.median(y[ok]-x[ok]):.3f}"
        f" p={s.pvalue:.2e}; {a} better on {better} sensors"
    )

print("\n== Clients")
for kind in ["iid", "noniid"]:
    cl = R["clients"].get(kind, [])
    if cl:
        ms = [c["mean_speed"] for c in cl]
        print(
            kind,
            "sizes",
            [c["sensors"] for c in cl],
            "mean speed range %.1f-%.1f" % (min(ms), max(ms)),
            "std of client means %.2f" % np.std(ms),
        )

# per-client 60-min MAE for non-IID: FedAvg vs local-only
g = R["clients"].get("noniid_groups")
if g:
    f, l = per_sensor("FedAvg GRU (non-IID)"), per_sensor(
        "Local-only GRU (non-IID)"
    )
    rows = []
    for i, s in enumerate(g):
        rows.append(
            {
                "client": i + 1,
                "sensors": len(s),
                "mean_speed": R["clients"]["noniid"][i]["mean_speed"],
                "fed": float(np.nanmean(f[s])),
                "local": float(np.nanmean(l[s])),
            }
        )
    print("\nper-client 60-min MAE (fed vs local):")
    for r in rows:
        print(r)
    json.dump(rows, open(f"{out}/per_client.json", "w"), indent=1)

json.dump(
    {"summary": summary, "tests": tests}, open(f"{out}/summary.json", "w"), indent=1
)
