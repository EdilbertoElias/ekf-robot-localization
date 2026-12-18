# Mobile Robot Localization with an Extended Kalman Filter

Lab (TP) for ROB312 / 5RO12, Navigation for Autonomous Systems, ENSTA Paris, 2026.

The base simulator comes from the course (authors: Goran Frehse, David Filliat, Nicolas Merlinge). I completed the EKF (motion and observation Jacobians, prediction and update loop, range-only and bearing-only modes, measurement gap) and wrote the experiment scripts.

## Experiments

- Q1-Q2: model, implementation and reference run
- Q3: measurement frequency
- Q4-Q5: tuning of the estimated noise covariances Q and R
- Q6: gap in the measurements
- Q7: number of landmarks
- Q8-Q9: range-only and bearing-only observations, effect of the initial error

Each run reports position RMSE, maximum error, heading RMSE and the share of errors inside ±3σ. Tables are in `resultats/tableaux.md`, figures in `resultats/`, and the report (French) in `rapport/rapport_TP_EKF.pdf`.

## Files

```
EKFLocalization_completo.py   completed EKF and simulator
experiences.py                runs all experiments (multiprocessing), writes metrics and figures
test_ekf.py                   tests the filter functions without the main loop
                              (python test_ekf.py EKFLocalization_completo.py)
resultats/                    figures, metriques.json, tableaux.md
rapport/                      LaTeX report, figure scripts, code annex
```

## Run

```
pip install numpy matplotlib sympy
python experiences.py
```
