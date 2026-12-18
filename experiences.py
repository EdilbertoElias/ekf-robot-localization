"""
Experiments for questions 3 to 9 of the EKF TP.
Usage: python experiences.py      (writes figures and tables into ./resultats)
Each configuration is run with 5 noise seeds; tables give the mean over the 5 runs.
Figures show the run with the original seed (123456).
"""
import os, json, sys
from math import pi
from multiprocessing import Pool
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import EKFLocalization_completo as E

OUT = "resultats"
os.makedirs(OUT, exist_ok=True)
SEEDS = [E.seed, 1, 2, 3, 4]
# nested maps for Q7-Q9: the n first landmarks of the same 100-landmark map
MAP100 = 140*(np.random.RandomState(7).rand(2, 100) - 1/2)
X0ERR = [3.0, -3.0, 3*pi/180]   # about 1 sigma of the initial covariance PEst

def mapn(n):
    return MAP100[:, :n].copy()

# ---- configurations -------------------------------------------------------
CONF = {}
def add(key, **kw):
    CONF[key] = kw

add("ref")
for d in [1, 5, 20, 100]:
    add(f"Q3_dt{d}", dt_meas=d)
for q in [0.01, 0.1, 1, 10, 100]:
    add(f"Q4_q{q}", qFactor=q)
for r in [0.01, 0.1, 1, 10, 100]:
    add(f"Q5_r{r}", rFactor=r)
add("Q6_gap", gap=(2500, 3500))
NS = [1, 2, 5, 10, 30, 100]
GRID = [0.1, 1, 10]
for n in NS:
    add(f"Q7_n{n}", nLandmarks=n, Map="n")
for n in [1, 5, 30]:
    for q in GRID:
        for r in GRID:
            add(f"Q7g_n{n}_q{q}_r{r}", nLandmarks=n, Map="n", qFactor=q, rFactor=r)
for mode, Qk in [("range", "Q8"), ("bearing", "Q9")]:
    for n in [1, 2, 5, 30]:
        add(f"{Qk}_n{n}", nLandmarks=n, Map="n", mode=mode)
        add(f"{Qk}_n{n}_x0", nLandmarks=n, Map="n", mode=mode, x0Error=X0ERR)
    for n in [5, 30]:
        for q in GRID:
            for r in GRID:
                add(f"{Qk}g_n{n}_q{q}_r{r}", nLandmarks=n, Map="n", mode=mode, qFactor=q, rFactor=r)

def kwargs(key, s):
    kw = dict(CONF[key])
    if kw.get("Map") == "n":
        kw["Map"] = mapn(kw["nLandmarks"])
    kw["noiseSeed"] = s
    return kw

def job(args):
    key, s = args
    try:
        m = E.run(**kwargs(key, s))["metrics"]
    except Exception as ex:   # divergence (e.g. singular matrix)
        m = {"error": repr(ex)}
    return key, s, m

# ---- figures ----------------------------------------------------------------
def compare(keys, labels, fname, comps=(0, 2), tlim=None, title=None):
    names = {0: "x (m)", 1: "y (m)", 2: r"$\theta$ (rad)"}
    fig, axs = plt.subplots(len(keys), len(comps), figsize=(6.2*len(comps), 1.9*len(keys)+0.6),
                            sharex=True, squeeze=False)
    for i, (k, lab) in enumerate(zip(keys, labels)):
        res = E.run(**kwargs(k, E.seed))
        t = res["time"]
        for j, c in enumerate(comps):
            ax = axs[i, j]
            ax.plot(t, res["hxError"][c], "b", lw=0.7)
            ax.plot(t, 3*res["hxVar"][c], "r", lw=0.9)
            ax.plot(t, -3*res["hxVar"][c], "r", lw=0.9)
            if res.get("gap"):
                ax.axvspan(*res["gap"], color="0.85", zorder=0)
            ax.grid(True, alpha=0.5)
            if tlim:
                ax.set_xlim(*tlim)
                w = (t >= tlim[0]) & (t <= tlim[1])
                lim = 1.15*max(np.max(3*res["hxVar"][c][w]), np.max(np.abs(res["hxError"][c][w])))
                ax.set_ylim(-lim, lim)
            if i == 0:
                ax.set_title(names[c] + " : erreur (bleu) et ±3σ (rouge)", fontsize=10)
            if j == 0:
                ax.set_ylabel(lab, fontsize=9)
    for ax in axs[-1]:
        ax.set_xlabel("temps (s)")
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, fname), dpi=120)
    plt.close(fig)

def full(key, fname, title):
    res = E.run(**kwargs(key, E.seed))
    E.plot_results(res, os.path.join(OUT, fname), title=title)

# ---- tables -------------------------------------------------------------------
COLS = [("rmse_pos", "RMSE pos (m)", "{:.2f}"), ("max_pos", "erreur max (m)", "{:.2f}"),
        ("rmse_theta_deg", "RMSE θ (°)", "{:.2f}"), ("mean_sig_pos", "σ pos moyen (m)", "{:.2f}"),
        ("in3s_x", "% ±3σ x", "{:.1f}"), ("in3s_y", "% ±3σ y", "{:.1f}"), ("in3s_theta", "% ±3σ θ", "{:.1f}")]

def mean_metrics(R, key):
    ms = [R[key][s] for s in SEEDS]
    if any("error" in m for m in ms):
        return None
    return {c: float(np.mean([m[c] for m in ms])) for c, _, _ in COLS}

def table(R, keys, labels, header):
    lines = [f"### {header}", "", "| config | " + " | ".join(h for _, h, _ in COLS) + " |",
             "|---" * (len(COLS) + 1) + "|"]
    for k, lab in zip(keys, labels):
        m = mean_metrics(R, k)
        if m is None:
            lines.append(f"| {lab} | " + " | ".join("diverge" for _ in COLS) + " |")
        else:
            lines.append(f"| {lab} | " + " | ".join(f.format(m[c]) for c, _, f in COLS) + " |")
    return "\n".join(lines) + "\n"

def best(R, prefix):
    """best tuning: consistent (>= 95 % inside ±3σ on x, y, θ) and lowest RMSE.
    Configs within 5 % of the lowest RMSE are equivalent; among them, keep the one
    whose σ is closest to the real error (σ pos / RMSE pos closest to 1)."""
    cand = []
    for k in CONF:
        if k.startswith(prefix):
            m = mean_metrics(R, k)
            if m and min(m["in3s_x"], m["in3s_y"], m["in3s_theta"]) >= 95:
                cand.append((m["rmse_pos"], abs(np.log(m["mean_sig_pos"]/m["rmse_pos"])), k))
    if not cand:
        return None
    rmin = min(c[0] for c in cand)
    return min((c[1], c[2]) for c in cand if c[0] <= 1.05*rmin)[1]

if __name__ == "__main__":
    jobs = [(k, s) for k in CONF for s in SEEDS]
    R = {k: {} for k in CONF}
    cache = os.path.join(OUT, "metriques.json")
    if "--reuse" in sys.argv and os.path.exists(cache):   # skip the runs, only redo tables and figures
        old = json.load(open(cache))
        R = {k: {int(s): m for s, m in old[k].items()} for k in CONF}
        jobs = []
    with Pool() as p:
        for i, (k, s, m) in enumerate(p.imap_unordered(job, jobs, chunksize=4)):
            R[k][s] = m
            if i % 50 == 0:
                print(f"{i}/{len(jobs)}", flush=True)
    json.dump({k: {str(s): m for s, m in v.items()} for k, v in R.items()},
              open(os.path.join(OUT, "metriques.json"), "w"), indent=1)

    md = ["# Résultats des expériences (moyenne sur 5 tirages de bruit)", ""]
    md.append(table(R, ["ref"], ["référence"], "Q2 : référence (QEst = QTrue, REst = RTrue, dt_meas = 1 s, 30 amers)"))
    md.append(table(R, [f"Q3_dt{d}" for d in [1, 5, 20, 100]], [f"dt_meas = {d} s" for d in [1, 5, 20, 100]], "Q3 : période des mesures"))
    md.append(table(R, [f"Q4_q{q}" for q in [0.01, 0.1, 1, 10, 100]], [f"QEst = {q}·QTrue" for q in [0.01, 0.1, 1, 10, 100]], "Q4 : bruit de dynamique du filtre"))
    md.append(table(R, [f"Q5_r{r}" for r in [0.01, 0.1, 1, 10, 100]], [f"REst = {r}·RTrue" for r in [0.01, 0.1, 1, 10, 100]], "Q5 : bruit de mesure du filtre"))
    md.append(table(R, ["ref", "Q6_gap"], ["sans trou", "trou 2500–3500 s"], "Q6 : trou de mesures"))
    md.append(table(R, [f"Q7_n{n}" for n in NS], [f"{n} amer(s)" for n in NS], "Q7 : nombre d'amers (réglage de référence, cartes emboîtées)"))
    for n in [1, 5, 30]:
        keys = [f"Q7g_n{n}_q{q}_r{r}" for q in GRID for r in GRID]
        md.append(table(R, keys, [f"q = {q}, r = {r}" for q in GRID for r in GRID], f"Q7 : réglage avec {n} amer(s) (QEst = q·QTrue, REst = r·RTrue)"))
        md.append(f"Meilleur réglage cohérent (≥ 95 % dans ±3σ) : {best(R, f'Q7g_n{n}_')}\n")
    for Qk, name in [("Q8", "distance seule (range only)"), ("Q9", "direction seule (angles only)")]:
        keys = [f"{Qk}_n{n}{x}" for n in [1, 2, 5, 30] for x in ["", "_x0"]]
        labs = [f"{n} amer(s){' + erreur initiale' if x else ''}" for n in [1, 2, 5, 30] for x in ["", "_x0"]]
        md.append(table(R, keys, labs, f"{Qk} : {name}, réglage de référence"))
        for n in [5, 30]:
            keys = [f"{Qk}g_n{n}_q{q}_r{r}" for q in GRID for r in GRID]
            md.append(table(R, keys, [f"q = {q}, r = {r}" for q in GRID for r in GRID], f"{Qk} : réglage avec {n} amers"))
            md.append(f"Meilleur réglage cohérent (≥ 95 % dans ±3σ) : {best(R, f'{Qk}g_n{n}_')}\n")
    md.append("Erreur initiale (« + erreur initiale ») : x0 = vrai + [3 m, −3 m, 3°], environ 1σ de PEst initiale.\n")
    md.append("Multiplier QEst et REst par le même facteur ne change pas le gain K (à l'initialisation près) : l'estimée est la même, seul σ est multiplié par la racine du facteur. Le « meilleur réglage » garde donc, parmi les réglages à RMSE équivalente (moins de 5 % d'écart), celui dont σ est le plus proche de l'erreur réelle.\n")
    open(os.path.join(OUT, "tableaux.md"), "w", encoding="utf-8").write("\n".join(md))

    # figures
    full("ref", "Q2_reference.png", "Q2 : référence")
    compare([f"Q3_dt{d}" for d in [1, 5, 20, 100]], [f"dt_meas={d} s" for d in [1, 5, 20, 100]], "Q3_dt_meas.png")
    compare([f"Q3_dt{d}" for d in [1, 5, 20, 100]], [f"dt_meas={d} s" for d in [1, 5, 20, 100]], "Q3_dt_meas_zoom.png", tlim=(1000, 1500))
    compare([f"Q4_q{q}" for q in [0.01, 0.1, 1, 10, 100]], [f"QEst={q}·QTrue" for q in [0.01, 0.1, 1, 10, 100]], "Q4_QEst.png")
    compare([f"Q5_r{r}" for r in [0.01, 0.1, 1, 10, 100]], [f"REst={r}·RTrue" for r in [0.01, 0.1, 1, 10, 100]], "Q5_REst.png")
    full("Q6_gap", "Q6_trou.png", "Q6 : trou de mesures 2500–3500 s")
    compare(["Q6_gap"], ["trou"], "Q6_trou_zoom.png", comps=(0, 1, 2), tlim=(2300, 3800))
    compare([f"Q7_n{n}" for n in NS], [f"{n} amer(s)" for n in NS], "Q7_nb_amers.png")
    for n in [1, 2]:
        full(f"Q7_n{n}", f"Q7_n{n}.png", f"Q7 : {n} amer(s)")
    for Qk in ["Q8", "Q9"]:
        compare([f"{Qk}_n{n}" for n in [1, 2, 5, 30]], [f"{n} amer(s)" for n in [1, 2, 5, 30]], f"{Qk}_nb_amers.png", comps=(0, 1, 2))
        compare([f"{Qk}_n{n}_x0" for n in [1, 2, 5, 30]], [f"{n} amer(s), x0 faux" for n in [1, 2, 5, 30]], f"{Qk}_erreur_initiale.png", comps=(0, 1, 2))
        for n in [1, 30]:
            full(f"{Qk}_n{n}_x0", f"{Qk}_n{n}_x0.png", f"{Qk} : {n} amer(s), erreur initiale")
    # RMSE vs number of landmarks
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for pref, lab in [("Q7_n", "distance + direction"), ("Q8_n", "distance seule"), ("Q9_n", "direction seule")]:
        ns = NS if pref == "Q7_n" else [1, 2, 5, 30]
        ys = [mean_metrics(R, f"{pref}{n}") for n in ns]
        ax.plot([n for n, y in zip(ns, ys) if y], [y["rmse_pos"] for y in ys if y], "o-", label=lab)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.grid(True, which="both", alpha=0.4)
    ax.set_xlabel("nombre d'amers"); ax.set_ylabel("RMSE position (m)"); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "Q7_Q8_Q9_rmse_vs_amers.png"), dpi=120); plt.close(fig)
    print("done")
