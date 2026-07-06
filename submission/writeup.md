# ARC Loan Recovery — Write-up

## Approach & model choice

After cleaning (see below) and feature engineering, I compared four models with
identical preprocessing under 5-fold cross-validation: a mean-only baseline,
Ridge regression, Random Forest, and HistGradientBoosting.

| model | RMSE | MAE | R² | Spearman ρ |
|---|---|---|---|---|
| **Ridge** | **0.1199** | **0.0969** | **0.610** | **0.782** |
| HistGB | 0.1216 | 0.0978 | 0.598 | 0.770 |
| Random Forest | 0.1252 | 0.1014 | 0.575 | 0.754 |
| Mean baseline | 0.1919 | 0.1600 | 0.000 | — |

Ridge won, narrowly but consistently across folds. I chose it as final model
— the signal here is close to additive/linear, and the simpler model that
ties or beats the alternatives on held-out error is preferable: transparent,
stable, cheap to retrain/monitor.

**Cleaning:** normalized `home_ownership` casing; recoded `dti = -999`
(documented sentinel for failed bureau pulls) to missing; `collateral_value`
is missing exactly when `collateral_flag = 0` (structurally zero, not
imputed); added missing-indicator flags for `emp_length_years`,
`annual_income`, `dti`, `revol_util` before imputing, since *whether* a
borrower withheld info can itself be predictive. **Excluded from features:**
`recoveries`/`collection_recovery_fee` (algebraically part of the target's
own formula — pure leakage) and `payment_plan_status` (absent from the test
file entirely, and an outcome that only firms up as recovery unfolds, so
unavailable at prediction time regardless).

## Evaluation metrics

Beyond RMSE/R², I tracked **MAE** (less sensitive to a few high-recovery
outliers), **Spearman rank correlation** (0.78 — ARC's real use case is
*ranking/prioritizing* accounts, not hitting an exact number), and a
**calibration check**: binning out-of-fold predictions into deciles and
comparing mean predicted vs. actual. This tracked the diagonal closely across
all ten bins (e.g. predicted 0.48 → actual 0.48; predicted 0.66 → actual
0.67), with no systematic bias at either end — a consistently-biased model
could still post a high R² while mispricing recovery value.

**A finding that changed how I read the R²:** splitting predictions by
`recovery_status` showed the overall R²=0.61 is mostly from separating
`Active` (mean recovery 0.20) from `Closed` (mean 0.45) loans — a near-free
win, since `Active` loans are just snapshots of an unfinished process.
*Within* `Closed` loans the model explains real variance (R²=0.53); *within*
`Active` loans it explains essentially none (R²=-0.04, no better than the
group mean), and `months_in_recovery` barely correlates with outcome there
either (r=-0.06). The model can tell "early in recovery" from "wrapped up,"
but not yet "this early-stage loan will outperform that one."

## Top features (permutation importance, held-out 20% split)

1. **`recovery_status`** (Active vs Closed) — by far the largest driver, for
   the censoring reason above.
2. **`days_past_due_at_default`** — more days delinquent at charge-off →
   lower recovery, consistent with recovery economics (older, more
   delinquent debt is harder to collect).
3. **`dti`** — higher debt-to-income at origination → lower recovery.

Rankings agree once Ridge's numeric inputs are standardized (raw-scale
coefficients aren't comparable across features like FICO ~600-850 vs DTI
~0-45). FICO has the expected sign (higher → more recovery) but a modest
standardized coefficient (~0.025, split across 3 collinear columns) —
smaller than expected going in, a reminder to check fitted numbers over
priors.

## What I'd want before trusting this in a real decision

- **Longer follow-up on `Active` loans**: the model can't yet distinguish
  good from bad *in-progress* accounts — the loans where a prediction is
  most actionable. Needs either more elapsed time or a survival/time-to-event
  model instead of a single snapshot target.
- **Drift monitoring**, since collections dynamics shift over time in ways a
  static training set can't capture.
- **Human-in-the-loop review** at the prediction extremes, where $ at stake
  and training-data density are both worst.
- **Fairness checks**: no protected attributes here, but `home_ownership` and
  `annual_income` can act as proxies — I'd want a disparate-impact check
  before this fed automated recovery-effort allocation.
- **More data on secured loans** (~22% of the set) to validate the
  collateral-coverage feature holds up on that smaller slice.
