"""Figures and tables of the report (run from the TP folder: python rapport/figures_rapport.py).
Needs resultats/metriques.json (created by experiences.py)."""
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

HERE = os.path.dirname(os.path.abspath(__file__))
TP = os.path.dirname(HERE)
sys.path.insert(0, TP)
os.chdir(TP)
import EKFLocalization_completo as E
import experiences as X

FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "lines.linewidth": 0.8})
W = 6.7  # inches, = \textwidth
R = json.load(open(os.path.join(TP, "resultats", "metriques.json")))

def run(key):
    return E.run(**X.kwargs(key, E.seed))

def errplot(ax, res, c, tlim=None, ylab=None):
    t = res["time"]
    ax.plot(t, res["hxError"][c], "b", lw=0.6)
    ax.plot(t, 3*res["hxVar"][c], "r")
    ax.plot(t, -3*res["hxVar"][c], "r")
    if res.get("gap"):
        ax.axvspan(*res["gap"], color="0.88", zorder=0)
    if tlim:
        ax.set_xlim(*tlim)
        w = (t >= tlim[0]) & (t <= tlim[1])
        lim = 1.15*max(np.max(3*res["hxVar"][c][w]), np.max(np.abs(res["hxError"][c][w])))
        ax.set_ylim(-lim, lim)
    ax.grid(True, alpha=0.4)
    if ylab:
        ax.set_ylabel(ylab)

def traj(ax, res, title=None, legend=True):
    Map = res["Map"]
    ax.plot(Map[0], Map[1], "*k", ms=4, label="amers")
    ax.plot(res["hxTrue"][0], res["hxTrue"][1], "-k", label="vraie")
    ax.plot(res["hxOdom"][0], res["hxOdom"][1], "-g", label="odométrie")
    ax.plot(res["hxEst"][0], res["hxEst"][1], "-r", label="EKF")
    P = 0.5*(res["PEst"] + res["PEst"].T)
    E.plot_covariance_ellipse(res["hxEst"][:, -1:], P, ax, "--r")
    ax.set_xlim(-70, 70); ax.set_ylim(-70, 70); ax.set_aspect("equal")
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    ax.grid(True, alpha=0.4)
    if title:
        ax.set_title(title)
    if legend:
        ax.legend(loc="upper left", framealpha=0.9)

COMMA = matplotlib.ticker.FuncFormatter(lambda v, pos: ("%g" % v).replace(".", ",").replace("-", "\u2212"))

def save(fig, name):
    for ax in fig.axes:   # French decimal comma on linear axes
        if ax.get_xscale() == "linear":
            ax.xaxis.set_major_formatter(COMMA)
        if ax.get_yscale() == "linear":
            ax.yaxis.set_major_formatter(COMMA)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(FIG, name))
    plt.close(fig)

# Fig 1: reference
res = run("ref")
fig = plt.figure(figsize=(W, 3.3))
traj(fig.add_subplot(1, 2, 1), res, legend=True)
for i, (c, lab) in enumerate([(0, "x (m)"), (1, "y (m)"), (2, r"$\theta$ (rad)")]):
    ax = fig.add_subplot(3, 2, 2*i + 2)
    errplot(ax, res, c, ylab=lab)
    ax.set_ylim(*((-3, 3) if c < 2 else (-0.15, 0.15)))
    if c < 2:
        ax.set_xticklabels([])
ax.set_xlabel("temps (s)")
save(fig, "fig_reference.pdf")

# Fig 2: dt_meas (theta, zoom)
fig, axs = plt.subplots(1, 3, figsize=(W, 1.9), sharex=True)
for ax, d in zip(axs, [1, 20, 100]):
    errplot(ax, run(f"Q3_dt{d}"), 2, tlim=(1000, 1500))
    ax.set_title(f"dt_meas = {d} s"); ax.set_xlabel("temps (s)")
axs[0].set_ylabel(r"erreur $\theta$ (rad)")
save(fig, "fig_dtmeas.pdf")

# Fig 3: QEst / REst extremes (theta)
cases = [("Q4_q0.01", r"$Q_{Est} = 0{,}01\,Q_{True}$"), ("Q4_q100", r"$Q_{Est} = 100\,Q_{True}$"),
         ("Q5_r0.01", r"$R_{Est} = 0{,}01\,R_{True}$"), ("Q5_r100", r"$R_{Est} = 100\,R_{True}$")]
fig, axs = plt.subplots(2, 2, figsize=(W, 3.0), sharex=True)
for ax, (k, lab) in zip(axs.flat, cases):
    errplot(ax, run(k), 2)
    ax.set_title(lab)
for ax in axs[:, 0]:
    ax.set_ylabel(r"erreur $\theta$ (rad)")
for ax in axs[1]:
    ax.set_xlabel("temps (s)")
save(fig, "fig_QR.pdf")

# Fig 4: measurement gap
res = run("Q6_gap")
fig, axs = plt.subplots(1, 3, figsize=(W, 1.9), sharex=True)
for ax, (c, lab) in zip(axs, [(0, "erreur x (m)"), (1, "erreur y (m)"), (2, r"erreur $\theta$ (rad)")]):
    errplot(ax, res, c, tlim=(2000, 4500))
    ax.set_title(lab); ax.set_xlabel("temps (s)")
save(fig, "fig_trou.pdf")

# Fig 5: landmarks, range only, angles only
def mean(k, c):
    return float(np.mean([m[c] for m in R[k].values()]))
fig = plt.figure(figsize=(W, 2.45))
ax = fig.add_subplot(1, 3, 1)
for pref, ns, lab, st in [("Q7_n", X.NS, "distance + direction", "o-"), ("Q8_n", [1, 2, 5, 30], "distance seule", "s-"),
                          ("Q9_n", [1, 2, 5, 30], "direction seule", "^-")]:
    ax.plot(ns, [mean(f"{pref}{n}", "rmse_pos") for n in ns], st, ms=3.5, label=lab)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xticks([1, 2, 5, 10, 30, 100]); ax.set_xticklabels(["1", "2", "5", "10", "30", "100"])
ax.set_yticks([0.2, 0.5, 1, 2]); ax.set_yticklabels(["0,2", "0,5", "1", "2"])
ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_xlabel("nombre d'amers"); ax.set_ylabel("RMSE position (m)")
ax.grid(True, which="both", alpha=0.4); ax.legend(loc="upper right")
traj(fig.add_subplot(1, 3, 2), run("Q8_n1_x0"), title="distance seule, 1 amer", legend=False)
traj(fig.add_subplot(1, 3, 3), run("Q9_n1_x0"), title="direction seule, 1 amer", legend=False)
save(fig, "fig_amers.pdf")

# Numbers used in the text and tables
keys = ["ref"] + [k for k in X.CONF if k.startswith(("Q3", "Q4", "Q5", "Q6", "Q7_", "Q8_", "Q9_"))] + \
       [k for k in X.CONF if "g_" in k]
out = {k: {c: round(mean(k, c), 3) for c in ["rmse_pos", "rmse_theta_deg", "max_pos", "mean_sig_pos",
                                             "in3s_x", "in3s_y", "in3s_theta", "final_odom_err"]} for k in keys}
json.dump(out, open(os.path.join(HERE, "chiffres.json"), "w"), indent=1)
print("ok")
