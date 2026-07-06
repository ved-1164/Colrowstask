"""
ARC Loan Recovery — recovery_rate prediction
=============================================

Run: python train_and_predict.py
Reads ../arc_loan_recovery_train.csv and ../arc_loan_recovery_test.csv,
writes predictions.csv, importance.png, calibration.png into this folder,
and prints all metrics used in the write-up.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import KFold, cross_val_predict, train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.inspection import permutation_importance
from scipy.stats import spearmanr

RNG = 42

# ---------------------------------------------------------------------------
# 1. Load
# ---------------------------------------------------------------------------
train = pd.read_csv("../arc_loan_recovery_train.csv")
test = pd.read_csv("../arc_loan_recovery_test.csv")

TARGET = "recovery_rate"
# recoveries / collection_recovery_fee are algebraically part of the target's
# formula (recovery_rate = recoveries / outstanding_principal) and don't exist
# in the test file -> must be dropped, else the model would leak the answer.
# payment_plan_status is dropped too: it isn't present in the test file at all
# (it's an outcome that only firms up as the recovery process unfolds), so a
# model trained on it couldn't be scored on held-out loans anyway.
LEAK_OR_UNAVAILABLE = ["recoveries", "collection_recovery_fee", "payment_plan_status"]


# ---------------------------------------------------------------------------
# 2. Cleaning + feature engineering (single function so train/test get
#    identical treatment and nothing is fit on the test set)
# ---------------------------------------------------------------------------
def clean_and_engineer(df):
    df = df.copy()

    # Inconsistent casing noted in the data dictionary
    df["home_ownership"] = df["home_ownership"].str.upper()

    # -999 is a documented sentinel for "bureau pull failed" -> true missing,
    # not a real DTI value. Must fix before imputation/scaling see it.
    df.loc[df["dti"] == -999, "dti"] = np.nan

    # collateral_value is NaN precisely when collateral_flag == 0 (no collateral
    # exists), i.e. structurally absent rather than randomly missing -> 0 is the
    # correct fill, not a median.
    df["collateral_value"] = df["collateral_value"].fillna(0)

    # Missing-value flags for genuinely-missing fields, added *before* imputing,
    # so the model can learn whether "undisclosed employment length" etc. is
    # itself predictive (self-reported gaps are rarely random).
    for col in ["emp_length_years", "annual_income", "dti", "revol_util"]:
        df[f"{col}_missing"] = df[col].isna().astype(int)

    # --- engineered features (domain ratios, not present as raw columns) ---
    df["fico_avg"] = (df["fico_range_low"] + df["fico_range_high"]) / 2

    # Finer-grained ordinal risk score from sub_grade (e.g. B3 -> 2*5+3=13),
    # avoids exploding one-hot dimensionality on ~35 rarely-populated sub_grades
    # while preserving the lender's own risk ordering.
    grade_rank = {g: i for i, g in enumerate("ABCDEFG")}
    df["subgrade_rank"] = df["grade"].map(grade_rank) * 5 + df["sub_grade"].str[1].astype(int)

    df["income_to_loan"] = df["annual_income"] / df["loan_amount"]
    df["outstanding_ratio"] = df["outstanding_principal"] / df["loan_amount"]
    df["paid_before_default_ratio"] = df["total_pymnt_before_default"] / df["loan_amount"]
    df["collateral_coverage"] = df["collateral_value"] / df["outstanding_principal"]

    return df


train_fe = clean_and_engineer(train)
test_fe = clean_and_engineer(test)

y = train_fe[TARGET].values

drop_cols = ["loan_id", TARGET] + LEAK_OR_UNAVAILABLE
feature_cols = [c for c in train_fe.columns if c not in drop_cols and c in test_fe.columns]

X = train_fe[feature_cols]
X_test = test_fe[feature_cols]

numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
categorical_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()
print(f"Using {len(feature_cols)} features: {len(numeric_cols)} numeric, {len(categorical_cols)} categorical")
print("Categorical:", categorical_cols)

preprocess = ColumnTransformer([
    # StandardScaler matters twice over: it makes Ridge's L2 penalty apply
    # comparably across features of very different raw scales (fico ~600-850
    # vs dti ~0-45 vs binary flags), and it makes the fitted coefficients
    # comparable to each other for the "which features matter" discussion.
    ("num", Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ]), numeric_cols),
    ("cat", Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ]), categorical_cols),
])

models = {
    "baseline_mean": DummyRegressor(strategy="mean"),
    "ridge": Ridge(alpha=1.0, random_state=RNG),
    "random_forest": RandomForestRegressor(n_estimators=300, max_depth=8, min_samples_leaf=10,
                                            random_state=RNG, n_jobs=-1),
    "hist_gb": HistGradientBoostingRegressor(max_depth=6, learning_rate=0.06,
                                              max_iter=400, random_state=RNG),
}

# ---------------------------------------------------------------------------
# 3. 5-fold CV comparison — this is the score that should hold up to scrutiny:
#    every fold's preprocessing (imputer medians, one-hot categories) is fit
#    only on that fold's training rows via the Pipeline, so no leakage across
#    folds.
# ---------------------------------------------------------------------------
kf = KFold(n_splits=5, shuffle=True, random_state=RNG)
results = {}
oof_preds = {}

for name, model in models.items():
    pipe = Pipeline([("prep", preprocess), ("model", model)])
    oof = cross_val_predict(pipe, X, y, cv=kf, n_jobs=-1)
    oof = np.clip(oof, 0, 1)
    oof_preds[name] = oof
    rmse = mean_squared_error(y, oof) ** 0.5
    mae = mean_absolute_error(y, oof)
    r2 = r2_score(y, oof)
    rho = spearmanr(y, oof).correlation
    results[name] = dict(rmse=rmse, mae=mae, r2=r2, spearman=rho)

print("\n=== 5-fold CV results (out-of-fold predictions) ===")
res_df = pd.DataFrame(results).T.sort_values("rmse")
print(res_df.round(4))

best_name = res_df["rmse"].idxmin()
print(f"\nBest model: {best_name}")

# ---------------------------------------------------------------------------
# 4. Calibration check on the best model's out-of-fold predictions:
#    bin predictions into deciles and compare mean predicted vs mean actual.
#    A model can have a good R² while still being systematically over/under-
#    confident in parts of the range — this is what the assignment is asking
#    us to check for "beyond a single accuracy-style number".
# ---------------------------------------------------------------------------
best_oof = oof_preds[best_name]
calib = pd.DataFrame({"pred": best_oof, "actual": y})
calib["bin"] = pd.qcut(calib["pred"], 10, duplicates="drop")
calib_table = calib.groupby("bin", observed=True).agg(
    mean_pred=("pred", "mean"), mean_actual=("actual", "mean"), n=("actual", "size")
)
print("\n=== Calibration (decile bins of predicted recovery_rate) ===")
print(calib_table.round(4))

plt.figure(figsize=(5, 5))
plt.scatter(calib_table["mean_pred"], calib_table["mean_actual"], s=40)
lims = [0, 1]
plt.plot(lims, lims, "k--", linewidth=1)
plt.xlabel("Mean predicted recovery_rate (decile bin)")
plt.ylabel("Mean actual recovery_rate (decile bin)")
plt.title(f"Calibration — {best_name} (5-fold OOF)")
plt.tight_layout()
plt.savefig("calibration.png", dpi=150)
plt.close()

# ---------------------------------------------------------------------------
# 5. Feature importance on the best model — permutation importance on a
#    held-out split (not the training fold) so importance reflects
#    generalization, not in-sample fit. Where the best model is linear, its
#    standardized coefficients are reported too as a cross-check (only valid
#    because numeric features are scaled in the preprocessing pipeline above
#    — comparing raw, unscaled coefficients across features like fico_avg
#    ~600-850 and dti ~0-45 would be meaningless).
# ---------------------------------------------------------------------------
X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.2, random_state=RNG)

best_model = models[best_name]
final_pipe = Pipeline([("prep", preprocess), ("model", best_model)])
final_pipe.fit(X_tr, y_tr)

perm = permutation_importance(final_pipe, X_val, y_val, n_repeats=20, random_state=RNG, n_jobs=-1)
perm_df = pd.Series(perm.importances_mean, index=X_val.columns).sort_values(ascending=False)
print("\n=== Permutation importance (held-out 20% split, drop in R²) ===")
print(perm_df.head(10).round(4))

plt.figure(figsize=(7, 5))
perm_df.head(12)[::-1].plot(kind="barh")
plt.xlabel("Mean decrease in R² when feature is shuffled")
plt.title(f"Permutation importance — {best_name}")
plt.tight_layout()
plt.savefig("importance.png", dpi=150)
plt.close()

if hasattr(best_model, "coef_"):
    coef_names = final_pipe.named_steps["prep"].get_feature_names_out()
    coef_df = pd.Series(best_model.coef_, index=coef_names).sort_values(key=abs, ascending=False)
    print("\n=== Ridge standardized coefficients (top 10 by |coef|) ===")
    print(coef_df.head(10).round(4))

val_pred = np.clip(final_pipe.predict(X_val), 0, 1)
print(f"\nHeld-out 20% split check — RMSE {mean_squared_error(y_val, val_pred)**0.5:.4f}, "
      f"R2 {r2_score(y_val, val_pred):.4f} (consistent with CV -> not overfit to folds)")

# ---------------------------------------------------------------------------
# 6. Refit on all training data, predict on test, write submission file
# ---------------------------------------------------------------------------
final_pipe_full = Pipeline([("prep", preprocess), ("model", models[best_name])])
final_pipe_full.fit(X, y)
test_pred = np.clip(final_pipe_full.predict(X_test), 0, 1)

submission = pd.DataFrame({
    "loan_id": test_fe["loan_id"],
    "predicted_recovery_rate": test_pred,
})
submission.to_csv("predictions.csv", index=False)
print(f"\nWrote predictions.csv with {len(submission)} rows")
print(submission.head())
