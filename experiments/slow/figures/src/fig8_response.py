#!/usr/bin/env python3
"""Figure X of Sec. 4.3 (LIEP-SLOW; draft 2026-11-17, rebuilt 2026-12-02 around the "slow drift" framing of the outline):
why a lock-in readout rejects slow drift, where real 1/f wander sits against that filter, and what it does to training.
Data from slow/figures/export.py (fig8_tol.dat, fig8_model.dat, fig8_train.dat, fig8_macros.tex); nothing typed.

  (a) the tolerable amplitude of a sinusoidal per-unit frequency wander against f / f_p for LIEP, square-wave EP and
      centered EP (one trained network, one ordinary batch; the wander-induced gradient error equals the estimator's own
      gradient at that amplitude). Higher is better. Lines: the demodulation-kernel model plus the measured fixed-detuning
      floor in quadrature. Kernel nulls are open markers. Shaded: where LIEP is the most tolerant estimator.
  (b) epoch-8 test accuracy with every estimator at one common (learning rate, amplitude): filled at centered EP's tuned
      pair, open at LIEP's; median and min-max of 3 seeds. Conditions: none, frequency ramp, gain ramp, in-band 1/f
      frequency flicker at the CMOS-ring level. SHOW_AC toggles the square-wave arm with a high-pass reader (owner's
      decision, outline item 3).
  (c) repair under drift (LIEP-RDRIFT, rerun from the EP-trained start by LIEP-EPINIT): the start network of Fig 7, damaged (Fig 7's draws 1-3), fine-tuned
      3 epochs on-device at the same common pair, under the 1/f flicker plus frequency ramp of (b)'s last group; epoch-3 test
      accuracy, median and min-max of the 3 draws. Grey bands: the same cell without drift (all estimators).

Renders on spark (plotly + kaleido, BROWSER_PATH set); strongarm has no plotly. Geometry and palette from regen/figures/src/liepfig.py.
"""
import math
import sys
from pathlib import Path

import plotly.graph_objects as go
from plotly.subplots import make_subplots

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent.parent / "regen" / "figures" / "src"))
import liepfig as L

L.FIGDIR = HERE.parent; L.DATA = L.FIGDIR / "data"
M = L.macros("fig8")
TOL = L.dat("fig8_tol.dat"); MOD = L.dat("fig8_model.dat"); TR = L.dat("fig8_train.dat")
NR = {"lockin": float(M["FigEightNrLockin"]), "static_sq": float(M["FigEightNrStatic"]), "centred": float(M["FigEightNrCentred"])}
SHOW_AC = False                                              # owner 2026-12-02: high-pass arm to the supplement

ARMS = [("lockin", L.HEBB, "LIEP"), ("static_sq", L.ANTIHOLO, "square-wave EP"), ("centred", L.HOLO, "centered EP")]
TARMS = [("lockin", L.HEBB, "circle", "LIEP"), ("static_sq", L.ANTIHOLO, "circle", "square-wave EP"),
         ("static_sq_ac", L.ANTIHOLO, "diamond", "square-wave EP, high-pass reader"), ("centred", L.HOLO, "circle", "centered EP")]
if not SHOW_AC: TARMS = [t for t in TARMS if t[0] != "static_sq_ac"]
CONDS = [("freq", "frequency<br>ramp"), ("gain", "gain<br>ramp"), ("flicker", "1/f frequency<br>flicker"), ("combo", "1/f freq. flicker<br>+ freq. ramp")]

XMAX = 1.4
XR = [-3.08, math.log10(XMAX) + 0.03]
YA = [-4.0, 0.9]                                             # log10 tolerance, units of K
MODEL_TO = 0.4                                               # the kernel model is drawn up to the first kernel null (LIEP, 0.5 f_p)
ADV_LO, ADV_HI = float(M["FigEightAdvLo"]), float(M["FigEightAdvHi"])
fs = sorted(set(TOL.f_over_fp))
prv = {b: a for a, b in zip(fs, fs[1:])}
nonnull = sorted(set(TOL[TOL.null == 0].f_over_fp))
above = min(x for x in nonnull if x > ADV_HI)
SH_LO, SH_HI = math.sqrt(ADV_LO * prv[ADV_LO]), math.sqrt(ADV_HI * above)   # shade to the geometric midpoints with the neighbours

# geometry (owner 2026-12-03, adding (c)): (a) across the top; (b) and (c), the two dot plots, side by side below on one
# accuracy axis; panel letters only, the text is in the caption. Owner 2026-12-03: the band strip under (a) (slow drift and
# platform 1/f bands) dropped, as the section no longer refers to device platforms
TOP, BOT, LM, RM = 10, 24, 40, 4
A_H, RG, B_H = 120, 48, 150                                    # (a), gap to the bottom row (holds (a)'s x title), (b)/(c) heights in points
PLOT_H = A_H + RG + B_H
XA, XB, XC = [0.0, 1.0], [0.11, 0.47], [0.65, 1.0]             # paper-x domains of (a), (b), (c)
yd = lambda lo, h: [lo / PLOT_H, (lo + h) / PLOT_H]
fig = make_subplots(rows=2, cols=2, specs=[[{"colspan": 2}, None], [{}, {}]])
# subplot order: (1,1) -> x/y = (a); (2,1) -> x2/y2 = (b); (2,2) -> x3/y3 = (c)
fig.update_xaxes(domain=XA, row=1, col=1); fig.update_yaxes(domain=yd(B_H + RG, A_H), row=1, col=1)
fig.update_xaxes(domain=XB, row=2, col=1); fig.update_yaxes(domain=yd(0, B_H), row=2, col=1)
fig.update_xaxes(domain=XC, row=2, col=2); fig.update_yaxes(domain=yd(0, B_H), row=2, col=2)

# ---- (a) tolerance
fig.add_vrect(x0=SH_LO, x1=SH_HI, fillcolor=L.rgba(L.HEBB, 0.08), line=dict(width=0), row=1, col=1, exclude_empty_subplots=False)
for arm, colour, _ in ARMS:
    m = MOD[(MOD.arm == arm) & (MOD.f_over_fp <= MODEL_TO)]
    fig.add_trace(go.Scatter(x=m.f_over_fp, y=NR[arm] / m.Hfloor, mode="lines", line=dict(color=L.rgba(colour, 0.5), width=L.pt(0.8)),
                             hoverinfo="skip"), row=1, col=1)
for arm, colour, _ in ARMS:
    t = TOL[(TOL.arm == arm) & (TOL.f_over_fp <= XMAX) & (TOL.null == 0)].sort_values("f_over_fp")
    hi_ = t[t.f_over_fp >= 0.3]
    fig.add_trace(go.Scatter(x=hi_.f_over_fp, y=hi_.tol, mode="lines", line=dict(color=L.rgba(colour, 0.5), width=L.pt(0.8), dash="dot"),
                             hoverinfo="skip"), row=1, col=1)
    fig.add_trace(go.Scatter(x=t.f_over_fp, y=t.tol, mode="markers", marker=dict(size=L.pt(2.6), color=colour),
                             error_y=dict(type="data", symmetric=False, array=t.tolhi - t.tol, arrayminus=t.tol - t.tollo,
                                          color=colour, thickness=L.pt(0.5), width=0), hoverinfo="skip"), row=1, col=1)
fig.add_vline(x=1.0, line=dict(color=L.GRAY, width=L.pt(0.5), dash="dash"), row=1, col=1, exclude_empty_subplots=False)
fig.add_annotation(x=0.0, y=YA[1], xref="x", yref="y", text="probe", showarrow=False, xanchor="right", yanchor="top", xshift=-2,
                   font=dict(size=L.pt(5.5), color=L.GRAY))
ky = 0.97
for arm, colour, name in ARMS:
    fig.add_annotation(x=0.015, y=ky, xref="x domain", yref="y domain", text=name, showarrow=False, xanchor="left", yanchor="top",
                       font=dict(size=L.pt(6.5), color=colour)); ky -= 0.075
fig.update_yaxes(L.AXIS, type="log", range=YA, title=dict(text="tolerable wander (K)", standoff=L.pt(2)),
                 tickvals=[1e-4, 1e-3, 1e-2, 1e-1, 1], ticktext=["10<sup>-4</sup>", "10<sup>-3</sup>", "10<sup>-2</sup>", "10<sup>-1</sup>", "1"], row=1, col=1)
fig.update_xaxes(L.AXIS, type="log", range=XR, row=1, col=1,
                 title=dict(text="wander frequency  f / f<sub>p</sub>", standoff=L.pt(2)),
                 tickvals=[0.001, 0.01, 0.1, 1], ticktext=[".001", ".01", ".1", "1"])

# ---- (b) training at centered EP's tuned settings, as a dot plot: one row per estimator and condition, the median of the 3
# seeds as a dot and their min-max as a line, accuracy horizontal (owner 2026-12-02: the vertical strip plot overlapped)
SEEDS = L.dat("fig8_train_seeds.dat")
ROW, GGAP = 1.0, 0.9                                             # row pitch and extra gap between condition groups
rows_y, gcent, y = {}, [], 0.0
for c, _ in CONDS:
    ys_ = []
    for arm, *_ in TARMS:
        rows_y[(c, arm)] = y; ys_.append(y); y -= ROW
    gcent.append(sum(ys_) / len(ys_)); y -= GGAP
YB = [y + GGAP - 0.7, 0.7]
CLEAN = SEEDS[(SEEDS.cond == "clean") & (SEEDS.pair == "setC") & SEEDS.arm.isin([t[0] for t in TARMS])].acc
fig.add_vrect(x0=CLEAN.min(), x1=CLEAN.max(), fillcolor=L.rgba(L.GRAY, 0.3), line=dict(width=0), row=2, col=1, exclude_empty_subplots=False)
fig.add_vline(x=0.1, line=dict(color=L.GRAY, width=L.pt(0.5), dash="dot"), row=2, col=1, exclude_empty_subplots=False)
for x_, text, xa in ((CLEAN.max(), "no drift", "right"), (0.1, "chance", "left")):
    fig.add_annotation(x=x_, y=YB[0], xref="x2", yref="y2", text=text, showarrow=False, xanchor=xa, yanchor="bottom",
                       xshift=-2 if xa == "right" else 2, font=dict(size=L.pt(5.5), color=L.GRAY))
for arm, colour, sym, _ in TARMS:
    for c, _ in CONDS:
        v = sorted(SEEDS[(SEEDS.cond == c) & (SEEDS.pair == "setC") & (SEEDS.arm == arm)].acc); assert len(v) == 3, (c, arm)
        yy = rows_y[(c, arm)]
        fig.add_trace(go.Scatter(x=[v[0], v[2]], y=[yy, yy], mode="lines", line=dict(color=colour, width=L.pt(0.8)), hoverinfo="skip"), row=2, col=1)
        fig.add_trace(go.Scatter(x=[v[1]], y=[yy], mode="markers", marker=dict(size=L.pt(3.6), color=colour, symbol=sym), hoverinfo="skip"),
                      row=2, col=1)
fig.update_xaxes(L.AXIS, range=[0, 0.92], tickvals=[0, 0.2, 0.4, 0.6, 0.8], ticktext=["0", ".2", ".4", ".6", ".8"],
                 title=dict(text="test accuracy", standoff=L.pt(2)), row=2, col=1)
fig.update_yaxes(L.AXIS, range=YB, tickvals=gcent, ticktext=[n for _, n in CONDS], ticks="", showline=False,
                 tickfont=dict(size=L.pt(6.5)), row=2, col=1)


# ---- (c) repair under drift, the same dot plot: one group per damage cell, the no-drift result of that cell as a grey band
REC = L.dat("fig8_recover_seeds.dat")
RARMS = [t for t in TARMS if t[0] in ("lockin", "static_sq", "centred")]
CELLS = [("none_0", "undamaged"), ("gaussian_4.7", "Gaussian<br>4.7× RMS"), ("stuck_zero_0.9", "90% random<br>opens"),
         ("stuck_sat_0.3", "30% stuck at<br>dynamic poles")]
crow, ccent, y = {}, [], 0.0
for c, _ in CELLS:
    ys_ = []
    for arm, *_ in RARMS:
        crow[(c, arm)] = y; ys_.append(y); y -= ROW
    ccent.append(sum(ys_) / len(ys_)); y -= GGAP
YC = [y + GGAP - 0.7, 0.7]
for c, _ in CELLS:
    nd = REC[(REC.cell == c) & (REC.cond == "clean")].acc; ys_ = [crow[(c, a)] for a, *_ in RARMS]
    fig.add_shape(type="rect", x0=nd.min(), x1=nd.max(), y0=min(ys_) - 0.5 * ROW, y1=max(ys_) + 0.5 * ROW, fillcolor=L.rgba(L.GRAY, 0.3),
                  line=dict(width=0), xref="x3", yref="y3")
fig.add_vline(x=0.1, line=dict(color=L.GRAY, width=L.pt(0.5), dash="dot"), row=2, col=2, exclude_empty_subplots=False)
for x_, text, xa in ((REC[(REC.cell == CELLS[-1][0]) & (REC.cond == "clean")].acc.max(), "no drift", "right"), (0.1, "chance", "left")):
    fig.add_annotation(x=x_, y=YC[0], xref="x3", yref="y3", text=text, showarrow=False, xanchor=xa, yanchor="bottom",
                       xshift=-2 if xa == "right" else 2, font=dict(size=L.pt(5.5), color=L.GRAY))
for arm, colour, sym, _ in RARMS:
    for c, _ in CELLS:
        v = sorted(REC[(REC.cell == c) & (REC.cond == "combo") & (REC.arm == arm)].acc); assert len(v) == 3, (c, arm)
        yy = crow[(c, arm)]
        fig.add_trace(go.Scatter(x=[v[0], v[2]], y=[yy, yy], mode="lines", line=dict(color=colour, width=L.pt(0.8)), hoverinfo="skip"), row=2, col=2)
        fig.add_trace(go.Scatter(x=[v[1]], y=[yy], mode="markers", marker=dict(size=L.pt(3.6), color=colour, symbol=sym), hoverinfo="skip"),
                      row=2, col=2)
fig.update_xaxes(L.AXIS, range=[0, 0.92], tickvals=[0, 0.2, 0.4, 0.6, 0.8], ticktext=["0", ".2", ".4", ".6", ".8"],
                 title=dict(text="test accuracy", standoff=L.pt(2)), row=2, col=2)
fig.update_yaxes(L.AXIS, range=YC, tickvals=ccent, ticktext=[n for _, n in CELLS], ticks="", showline=False,
                 tickfont=dict(size=L.pt(6.5)), row=2, col=2)

HEIGHT = PLOT_H + TOP + BOT
fig.update_layout(L.layout(HEIGHT, margin=dict(l=L.pt(LM), r=L.pt(RM), t=L.pt(TOP), b=L.pt(BOT))))
lab = lambda x, y, letter: fig.add_annotation(x=x, y=y, xref="paper", yref="paper", text=f"<b>({letter})</b>", showarrow=False,
                                           xanchor="right", yanchor="bottom", xshift=-L.pt(26), font=dict(size=L.FS_PANEL, color="black"))
yb = B_H / PLOT_H + L.pt(4) / L.pt(PLOT_H)
lab(XA[0], 1.0, "a"); lab(XB[0], yb, "b"); lab(XC[0], yb, "c")
L.save(fig, "fig8_response")
