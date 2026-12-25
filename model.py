"""
AstraZeneca / Rhythm valuation. $ in millions unless noted.
Valued at 1 Jan 2027, year-end discounting, forecast 2027-2040, then a
shrinking terminal value. Same math as the DCF tab in the workbook.
"""
import numpy as np

YEARS = list(range(2027, 2041))
N = len(YEARS)

BASE = dict(
    # ---- Deal / market ----
    offer_px=128.0, fees=120.0, cvr_amt=14.0, fd_shares=78.906,   # 10,100 / 128
    unaffected_px=86.44, cvr_ontime=0.50, cvr_cotherapy=0.05, current_px=127.55, net_cash=220.0,
    # ---- Imcivree genetic (BBS, POMC/LEPR) ----
    gen_2026=215.0, gen_growth=[0.08, 0.07, 0.05, 0.03, 0.02] + [0.0] * 9,
    # ---- Imcivree acquired HO, US ----
    ho_pts=10000, ho_dx=0.80, ho_peak_pen=0.635, ho_price=0.280,   # price $mm/pt/yr
    ho_ramp=[0.30, 0.50, 0.70, 0.85, 1.00] + [1.0] * 9,
    ho_exus_ratio=0.45,                                          # ex-US as % of prior-yr US
    # ---- Imcivree LOE ----
    loe_year=2034, loe_erosion=0.15,
    # ---- Bivamelagon / next-gen (incremental, HO + LCM) ----
    biva_peak=700.0, biva_pos=0.55, biva_launch=2030,
    biva_ramp=[0.25, 0.50, 0.75, 1.00], biva_exus_share=0.35,
    # ---- Prader-Willi (CVR indication) ----
    pws_pts=15000, pws_dx=0.85, pws_peak_pen=0.30, pws_price=0.250,
    pws_exus_ratio=0.50, pws_pos=0.30, pws_launch=2030,
    pws_ramp=[0.20, 0.45, 0.70, 0.90, 1.00],
    # ---- Costs ----
    cogs_pct=0.14, var_sga_pct=0.10, fixed_sga_2027=300.0, fixed_sga_growth=0.04,
    rd=[230, 260, 270, 250, 220] + [200] * 9,
    lgchem=[70, 70, 70, 70] + [0] * 10,
    nwc_pct=0.10, tax=0.21, tv_growth=-0.02,
    # ---- Buyer-specific ----
    wacc=0.095, opex_syn=0.0, exus_uplift=0.0,
)


def revenue(p, mult=1.0, biva_on=None, pws_on=None, biva_delay=0, pws_delay=0,
            exus_uplift=None):
    """Return dict of revenue arrays. biva_on/pws_on: None = probability-weighted,
    1/0 = scenario outcome (Monte Carlo)."""
    up = p["exus_uplift"] if exus_uplift is None else exus_uplift
    gen = np.zeros(N); hous = np.zeros(N); hoex = np.zeros(N)
    biva = np.zeros(N); pws = np.zeros(N)
    g = p["gen_2026"]
    ho_peak = p["ho_pts"] * p["ho_dx"] * p["ho_peak_pen"] * p["ho_price"]
    prev_us = 90.0  # 2026E HO US revenue (est. from Q3 run-rate)
    for i, y in enumerate(YEARS):
        loe = (1 - p["loe_erosion"]) ** max(0, y - p["loe_year"])
        g = g * (1 + p["gen_growth"][i])
        gen[i] = g * loe * (1 + 0.35 * up)
        us = ho_peak * p["ho_ramp"][i]
        hous[i] = us * loe
        hoex[i] = p["ho_exus_ratio"] * prev_us * (1 + up) * loe
        prev_us = us
        # bivamelagon
        k = y - (p["biva_launch"] + biva_delay)
        if k >= 0:
            r = p["biva_ramp"][min(k, len(p["biva_ramp"]) - 1)]
            w = p["biva_pos"] if biva_on is None else biva_on
            biva[i] = p["biva_peak"] * r * w * (1 + p["biva_exus_share"] * up)
        # PWS
        k = y - (p["pws_launch"] + pws_delay)
        if k >= 0:
            r = p["pws_ramp"][min(k, len(p["pws_ramp"]) - 1)]
            w = p["pws_pos"] if pws_on is None else pws_on
            us_pws = p["pws_pts"] * p["pws_dx"] * p["pws_peak_pen"] * p["pws_price"]
            pws[i] = us_pws * r * w * (1 + p["pws_exus_ratio"] * (1 + up))
    tot = (gen + hous + hoex + biva + pws) * mult
    return dict(gen=gen * mult, hous=hous * mult, hoex=hoex * mult,
                biva=biva * mult, pws=pws * mult, total=tot)


def cashflows(p, rev):
    tot = rev["total"]
    fixed_sga = np.array([p["fixed_sga_2027"] * (1 + p["fixed_sga_growth"]) ** i for i in range(N)])
    syn = np.array([0.0] + [0.5] + [1.0] * (N - 2)) * p["opex_syn"]
    var_cost = tot * (p["cogs_pct"] + p["var_sga_pct"])
    rd = np.array(p["rd"], float)
    ebit = tot - var_cost - fixed_sga - rd + syn
    prev = np.concatenate([[330.0], tot[:-1]])  # 2026E revenue
    nwc = (tot - prev) * p["nwc_pct"]
    fcf = ebit * (1 - p["tax"]) - nwc - np.array(p["lgchem"], float)
    return dict(ebit=ebit, fcf=fcf, fixed_sga=fixed_sga, syn=syn, var_cost=var_cost, nwc=nwc)


def equity_per_share(p, rev=None, cf=None):
    rev = rev if rev is not None else revenue(p)
    cf = cf if cf is not None else cashflows(p, rev)
    w = p["wacc"]; g = p["tv_growth"]
    df = np.array([(1 + w) ** -(i + 1) for i in range(N)])
    pv = (cf["fcf"] * df).sum()
    tv = cf["fcf"][-1] * (1 + g) / (w - g) * df[-1]
    ev = pv + tv
    return (ev + p["net_cash"]) / p["fd_shares"], ev, pv, tv


def buyer(p_overrides):
    p = dict(BASE); p.update(p_overrides); return p


STANDALONE = buyer({})
AZ = buyer(dict(wacc=0.070, opex_syn=120.0, exus_uplift=0.20))
LILLY = buyer(dict(wacc=0.075, opex_syn=150.0, exus_uplift=0.10))

if __name__ == "__main__":
    for name, p in [("Standalone", STANDALONE), ("AZ", AZ), ("Lilly", LILLY)]:
        r = revenue(p); c = cashflows(p, r); v = equity_per_share(p, r, c)
        print(f"{name:10s} value/sh ${v[0]:7.2f}  EV {v[1]:8.0f}  TV share {v[3]/v[1]:.0%}")
    r = revenue(AZ, biva_on=1, pws_on=1)
    print("Unrisked peak (AZ):", round(r["total"].max()))
    r = revenue(STANDALONE)
    print("Risked revenue:", [int(x) for x in r["total"]])
    print("Risked 2032:", round(r["total"][5]))
