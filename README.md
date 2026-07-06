# ARC Loan Recovery — Colrows AI/ML Internship Assignment

Predicting `recovery_rate` — the fraction of a defaulted loan's outstanding
principal that ARC (an Asset Reconstruction Company) ultimately recovers —
for 2,000 held-out loans, given 7,000 labeled training loans.

## Repo layout

| Path | Contents |
|---|---|
| `Colrows_assignment_ARC_.docx` | Original assignment brief |
| `DATA_DICTIONARY.md` | Column-by-column description of the dataset |
| `arc_loan_recovery_train.csv` | 7,000 loans, includes target (`recovery_rate`) |
| `arc_loan_recovery_test.csv` | 2,000 loans, target removed — the prediction set |
| `submission/` | **The actual deliverable** — code, predictions, write-up. Start there. |

## Quick links

- [`submission/train_and_predict.py`](submission/train_and_predict.py) — the full pipeline
- [`submission/predictions.csv`](submission/predictions.csv) — final predictions
- [`submission/writeup.md`](submission/writeup.md) — approach, metrics, top features, caveats
- [`submission/README.md`](submission/README.md) — how to run the pipeline and a results summary

## Result at a glance

Ridge regression (selected over Random Forest / HistGradientBoosting via
5-fold CV): RMSE 0.120, MAE 0.097, R² 0.610, Spearman ρ 0.782. Full detail
and caveats in [`submission/writeup.md`](submission/writeup.md).
