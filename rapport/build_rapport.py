"""Fills template.tex with the numbers of chiffres.json and compiles rapport_TP_EKF.pdf."""
import json, os, subprocess
HERE = os.path.dirname(os.path.abspath(__file__))
C = json.load(open(os.path.join(HERE, "chiffres.json")))
def fr(v, d=2):
    return f"{v:.{d}f}".replace(".", "{,}")
def g(k, c, d=2):
    return fr(C[k][c], d)
def pin(k):
    return fr(min(C[k]["in3s_x"], C[k]["in3s_y"], C[k]["in3s_theta"]), 1)

rows = [f"{d} & {g(f'Q3_dt{d}','rmse_pos')} & {g(f'Q3_dt{d}','rmse_theta_deg',1)} & {g(f'Q3_dt{d}','mean_sig_pos')} & {pin(f'Q3_dt{d}')} \\\\" for d in [1, 5, 20, 100]]
tab_q3 = "\\begin{tabular}{ccccc}\\toprule\n\\texttt{dt\\_meas} (s) & RMSE pos. (m) & RMSE $\\theta$ ($^\\circ$) & $\\sigma$ pos. moyen (m) & \\% $\\pm3\\sigma$ \\\\\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\\end{tabular}"

rows = []
for c, lab in [(0.01, "0{,}01"), (0.1, "0{,}1"), (1, "1"), (10, "10"), (100, "100")]:
    q, r = f"Q4_q{c}", f"Q5_r{c}"
    rows.append(f"{lab} & {g(q,'rmse_pos')} & {g(q,'rmse_theta_deg',1)} & {pin(q)} & {g(r,'rmse_pos')} & {g(r,'rmse_theta_deg',1)} & {g(r,'max_pos',1)} & {pin(r)} \\\\")
tab_qr = ("\\begin{tabular}{c ccc cccc}\\toprule\n & \\multicolumn{3}{c}{Q4 : $\\Qest=c\\,\\Qtrue$} & \\multicolumn{4}{c}{Q5 : $\\Rest=c\\,\\Rtrue$}\\\\\n"
          "\\cmidrule(lr){2-4}\\cmidrule(lr){5-8}\n$c$ & RMSE pos. (m) & RMSE $\\theta$ ($^\\circ$) & \\% $\\pm3\\sigma$ & RMSE pos. (m) & RMSE $\\theta$ ($^\\circ$) & err. max (m) & \\% $\\pm3\\sigma$\\\\\\midrule\n"
          + "\n".join(rows) + "\n\\bottomrule\\end{tabular}")

rows = []
for n in [1, 2, 5, 10, 30, 100]:
    cells = [str(n), g(f"Q7_n{n}", "rmse_pos"), g(f"Q7_n{n}", "rmse_theta_deg", 1)]
    for p in ["Q8", "Q9"]:
        k = f"{p}_n{n}"
        cells += [g(k, "rmse_pos"), g(k, "rmse_theta_deg", 1)] if k in C else ["--", "--"]
    rows.append(" & ".join(cells) + " \\\\")
tab_n = ("\\begin{tabular}{c cc cc cc}\\toprule\n & \\multicolumn{2}{c}{distance + direction} & \\multicolumn{2}{c}{distance seule (Q8)} & \\multicolumn{2}{c}{direction seule (Q9)}\\\\\n"
         "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\namers & pos. (m) & $\\theta$ ($^\\circ$) & pos. (m) & $\\theta$ ($^\\circ$) & pos. (m) & $\\theta$ ($^\\circ$)\\\\\\midrule\n"
         + "\n".join(rows) + "\n\\bottomrule\\end{tabular}")

ref = C["ref"]
rep = {
 "%%TAB_Q3%%": tab_q3, "%%TAB_QR%%": tab_qr, "%%TAB_N%%": tab_n,
 "%%REF_POS%%": g("ref", "rmse_pos"), "%%REF_TH%%": g("ref", "rmse_theta_deg", 1),
 "%%REF_IN%%": fr(min(ref["in3s_x"], ref["in3s_y"], ref["in3s_theta"]), 1) + "~\\%",
 "%%REF_SIG%%": g("ref", "mean_sig_pos"), "%%ODOM%%": fr(ref["final_odom_err"], 0),
 "%%Q100%%": g("Q4_q100", "rmse_pos"), "%%R001MAX%%": g("Q5_r0.01", "max_pos", 1),
 "%%R100%%": g("Q5_r100", "rmse_pos"), "%%R100TH%%": g("Q5_r100", "rmse_theta_deg", 1),
 "%%N1%%": g("Q7_n1", "rmse_pos", 1), "%%N1SIG%%": g("Q7_n1", "mean_sig_pos", 1), "%%N2%%": g("Q7_n2", "rmse_pos"),
 "%%G30_1010%%": g("Q7g_n30_q10_r10", "rmse_pos"), "%%G30_11%%": g("Q7g_n30_q1_r1", "rmse_pos"),
 "%%G1_101%%": g("Q7g_n1_q10_r1", "rmse_pos"),
 "%%R2%%": g("Q8_n2", "rmse_pos"), "%%R30%%": g("Q8_n30", "rmse_pos"),
 "%%B2%%": g("Q9_n2", "rmse_pos"), "%%B5%%": g("Q9_n5", "rmse_pos"), "%%B30%%": g("Q9_n30", "rmse_pos"),
 "%%G5B%%": g("Q9g_n5_q1_r10", "rmse_pos"),
 "%%R1%%": g("Q8_n1", "rmse_pos", 1), "%%R1X%%": g("Q8_n1_x0", "rmse_pos", 1),
 "%%B1%%": g("Q9_n1", "rmse_pos", 1), "%%B1X%%": g("Q9_n1_x0", "rmse_pos", 1),
}
s = open(os.path.join(HERE, "template.tex"), encoding="utf-8").read()
for a, b in rep.items():
    s = s.replace(a, b)  # une clé peut ne plus être utilisée dans le texte
assert "%%" not in s
open(os.path.join(HERE, "rapport_TP_EKF.tex"), "w", encoding="utf-8").write(s)
import shutil  # codes en annexe
os.makedirs(os.path.join(HERE, "code"), exist_ok=True)
# dans le rapport, le filtre complété garde le nom du fichier du TP : EKFLocalization.py
for src, dst in (("EKFLocalization_completo.py", "EKFLocalization.py"), ("experiences.py", "experiences.py")):
    txt = open(os.path.join(HERE, "..", src), encoding="utf-8").read()
    open(os.path.join(HERE, "code", dst), "w", encoding="utf-8").write(txt.replace("EKFLocalization_completo", "EKFLocalization"))
for _ in range(2):
    r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "rapport_TP_EKF.tex"], cwd=HERE, capture_output=True)
print("pdflatex exit", r.returncode)

import zipfile
with zipfile.ZipFile(os.path.join(HERE, "rapport_TP_EKF_overleaf.zip"), "w", zipfile.ZIP_DEFLATED) as z:
    z.write(os.path.join(HERE, "rapport_TP_EKF.tex"), "rapport_TP_EKF.tex")
    for sub in ("imgs", "figures", "code"):
        for f in sorted(os.listdir(os.path.join(HERE, sub))):
            z.write(os.path.join(HERE, sub, f), f"{sub}/{f}")
print("zip Overleaf ok")
