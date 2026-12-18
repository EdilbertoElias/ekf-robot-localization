"""Testa as funções do TP (sem rodar o loop principal).
Uso: python test_ekf.py <caminho para EKFLocalization.py>
"""
import ast, sys
import numpy as np
from math import pi

src = open(sys.argv[1], encoding="utf-8").read()
tree = ast.parse(src)
# mantém só imports e definições de funções (ignora a simulação e o loop)
keep = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom, ast.FunctionDef))]
ns = {}
exec(compile(ast.Module(body=keep, type_ignores=[]), "EKF", "exec"), ns)

rng = np.random.default_rng(0)
Map = 140 * (rng.random((2, 5)) - 0.5)
dt = 1.0
eps = 1e-6
ok = True

def wrap_diff(d, angle_rows):
    for i in angle_rows:
        d[i] = (d[i] + pi) % (2 * pi) - pi
    return d

def check(name, got, ref, tol=1e-4):
    global ok
    got, ref = np.asarray(got, float), np.asarray(ref, float)
    if got.shape != ref.shape:
        print(f"[FALHA] {name}: shape {got.shape}, esperado {ref.shape}"); ok = False; return
    err = np.max(np.abs(got - ref))
    status = "OK   " if err < tol else "FALHA"
    if err >= tol: ok = False
    print(f"[{status}] {name}: erro máx = {err:.2e}")
    if err >= tol:
        print("   obtido:\n", np.round(got, 5), "\n   referência:\n", np.round(ref, 5))

for trial in range(3):
    x = np.array([[rng.uniform(-50, 50)], [rng.uniform(-50, 50)], [rng.uniform(-3, 3)]])
    u = np.array([[rng.uniform(-1, 1)], [rng.uniform(-1, 1)], [rng.uniform(-0.1, 0.1)]])
    i = int(rng.integers(0, Map.shape[1]))
    print(f"--- estado de teste {trial+1} ---")

    # f deve coincidir com tcomp (mesmo modelo usado pelo simulador)
    check("motion_model == tcomp", ns["motion_model"](x, u, dt), ns["tcomp"](x, u, dt))

    # h: referência direta
    dx, dy = Map[0, i] - x[0, 0], Map[1, i] - x[1, 0]
    zref = np.array([[np.hypot(dx, dy)], [(np.arctan2(dy, dx) - x[2, 0] + pi) % (2*pi) - pi]])
    check("observation_model", ns["observation_model"](x, i, Map), zref)

    # jacobianas por diferenças finitas
    f0 = ns["motion_model"](x, u, dt)
    Fnum = np.hstack([wrap_diff(ns["motion_model"](x + eps*np.eye(3)[:, [j]], u, dt) - f0, [2]) / eps for j in range(3)])
    check("F (df/dx)", ns["F"](x, u, dt), Fnum)

    Gnum = np.hstack([wrap_diff(ns["motion_model"](x, u + eps*np.eye(3)[:, [j]], dt) - f0, [2]) / eps for j in range(3)])
    check("G (df/du)", ns["G"](x, u, dt), Gnum)

    h0 = ns["observation_model"](x, i, Map)
    Hnum = np.hstack([wrap_diff(ns["observation_model"](x + eps*np.eye(3)[:, [j]], i, Map) - h0, [1]) / eps for j in range(3)])
    check("get_obs_jac (dh/dx)", ns["get_obs_jac"](x, i, Map), Hnum)

print("\nTUDO OK" if ok else "\nHÁ FALHAS")
