"""
Runs 10,000 trial and launch outcomes through model.py.
A path counts as a win if value beats $128, deal fees and the CVR, when it pays.
python montecarlo.py writes mc_results.json and two charts.
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from model import BASE, AZ, LILLY, STANDALONE, revenue, cashflows, equity_per_share

RNG = np.random.default_rng(2026)   # fixed seed -> reproducible results
PATHS = 10_000
CVR_DEADLINE = 2030   # bivamelagon / RM-718 monotherapy outside date


def draw():
    return dict(
        biva_on=float(RNG.random() < BASE["biva_pos"]),
        pws_on=float(RNG.random() < BASE["pws_pos"]),
        ho_peak_pen=RNG.triangular(0.45, 0.635, 0.75),
        ho_price=RNG.triangular(0.24, 0.28, 0.31),
        biva_peak=RNG.triangular(400, 700, 1100),
        pws_peak_pen=RNG.triangular(0.18, 0.30, 0.42),
        biva_delay=int(RNG.choice([0, 1, 2], p=[0.6, 0.3, 0.1])),
        pws_delay=int(RNG.choice([0, 1, 2], p=[0.5, 0.35, 0.15])),
        loe_year=int(RNG.integers(2032, 2037)),
        cotherapy=bool(RNG.random() < BASE['cvr_cotherapy']),
    )


def path_value(buyer, d):
    p = dict(buyer)
    for k in ("ho_peak_pen", "ho_price", "biva_peak", "pws_peak_pen", "loe_year"):
        p[k] = d[k]
    r = revenue(p, biva_on=d["biva_on"], pws_on=d["pws_on"],
                biva_delay=d["biva_delay"], pws_delay=d["pws_delay"])
    v = equity_per_share(p, r, cashflows(p, r))[0]
    approval_year = BASE["pws_launch"] + d["pws_delay"]
    mono = d["pws_on"] == 1 and approval_year <= CVR_DEADLINE
    pays = mono or d["cotherapy"]
    approval_year = approval_year if mono else 2032
    cvr_pv = BASE["cvr_amt"] * (1 + buyer["wacc"]) ** -(approval_year - 2026) if pays else 0.0
    return v, cvr_pv, pays


def run():
    draws = [draw() for _ in range(PATHS)]
    out = {}
    for name, b in [("standalone", STANDALONE), ("az", AZ), ("lilly", LILLY)]:
        vals, cvrs, pays = zip(*(path_value(b, d) for d in draws))
        vals = np.array(vals); cvrs = np.array(cvrs)
        npv = vals - BASE["offer_px"] - cvrs - BASE["fees"] / BASE["fd_shares"]
        out[name] = dict(
            mean=float(vals.mean()), p5=float(np.percentile(vals, 5)),
            p25=float(np.percentile(vals, 25)), p50=float(np.median(vals)),
            p75=float(np.percentile(vals, 75)), p95=float(np.percentile(vals, 95)),
            prob_value_gt_deal=float((npv > 0).mean()),
            prob_value_gt_150=float((vals > 150).mean()),
            mean_npv=float(npv.mean()), cvr_pay_rate=float(np.mean(pays)),
            vals=vals,
        )
    # outcome buckets (AZ view)
    az_vals = out["az"]["vals"]
    b = np.array([d["biva_on"] for d in draws]); w = np.array([d["pws_on"] for d in draws])
    buckets = {
        "Both fail": az_vals[(b == 0) & (w == 0)],
        "Bivamelagon only": az_vals[(b == 1) & (w == 0)],
        "PWS only": az_vals[(b == 0) & (w == 1)],
        "Both succeed": az_vals[(b == 1) & (w == 1)],
    }
    out["az_buckets"] = {k: dict(share=float(len(v) / PATHS), mean=float(v.mean())) for k, v in buckets.items()}
    return out, draws


def charts(out):
    import os
    os.makedirs("charts", exist_ok=True)
    navy, gold, grey = "#0A2240", "#B08D57", "#8A94A6"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=200)
    bins = np.linspace(40, 260, 89)
    ax.hist(out["standalone"]["vals"], bins=bins, color=grey, alpha=0.55, label="Rhythm standalone (9.5% WACC)")
    ax.hist(out["az"]["vals"], bins=bins, color=navy, alpha=0.85, label="AstraZeneca view (synergies, 7.0% WACC)")
    for x, lab, c in [(128, "$128 offer", gold), (86.44, "$86.44 unaffected", grey)]:
        ax.axvline(x, color=c, lw=2, ls="--"); ax.text(x + 2, ax.get_ylim()[1] * 0.92, lab, color=c, fontsize=9)
    ax.set_xlabel("Equity value per Rhythm share ($)"); ax.set_ylabel("Number of simulated paths")
    ax.set_title("10,000-path Monte Carlo: value per share", loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=8, loc="upper right", bbox_to_anchor=(1, 0.8))
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    fig.tight_layout(); fig.savefig("charts/mc_histogram.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=200)
    names = list(out["az_buckets"].keys())
    means = [out["az_buckets"][n]["mean"] for n in names]
    shares = [out["az_buckets"][n]["share"] for n in names]
    bars = ax.bar(names, means, color=[grey, navy, navy, gold])
    ax.axhline(128, color=gold, ls="--", lw=1.5); ax.text(3.45, 130, "$128", color=gold, ha="right", fontsize=9)
    for bar, m, s in zip(bars, means, shares):
        ax.text(bar.get_x() + bar.get_width() / 2, m + 3, f"${m:.0f}\n({s:.0%} of paths)", ha="center", fontsize=8)
    ax.set_ylabel("Mean value / share ($)"); ax.set_ylim(0, max(means) * 1.25)
    ax.set_title("AstraZeneca view by clinical outcome", loc="left", fontweight="bold")
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    fig.tight_layout(); fig.savefig("charts/mc_outcomes.png"); plt.close(fig)


if __name__ == "__main__":
    out, _ = run()
    charts(out)
    slim = {k: ({kk: vv for kk, vv in v.items() if kk != "vals"} if isinstance(v, dict) else v) for k, v in out.items()}
    json.dump(slim, open("mc_results.json", "w"), indent=2)
    print(json.dumps(slim, indent=2))
