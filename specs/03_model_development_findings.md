# GSK Model Review and Inference Handoff (Upgraded XGBoost)

One fitted **XGBoost Regressor** (`xgboost.XGBRegressor`) inside a standard scikit-learn `Pipeline` serves each dataset across horizons `1..12`. See the executed [02_model_development.ipynb](../notebooks/02_model_development.ipynb) and [model_registry.json](../pickle/model_registry.json).

## Model Formulations (XGBoost-Only, Official Docs Syntax)

Both pipelines use `ColumnTransformer(...).set_output(transform="pandas")` + `OneHotEncoder` + `XGBRegressor(tree_method="hist", monotone_constraints={...})`:

- **OPEX (`opex_xgboost.pkl`) — Residual Target + Monotone Constraints:**
  - Trains on `y = actual_opex_gbp - planned_payroll_gbp` (`max_depth=3`, `n_estimators=200`, `reg_lambda=5.0`), with positive monotone constraints on `planned_headcount`, `avg_salary_gbp`, and `planned_payroll_gbp`.
  - Reconstructs `predicted_gbp = raw_pred + planned_payroll_gbp` so headcount and salary scenarios scale smoothly past the 2020–2024 training range.
- **Vendor (`vendor_xgboost.pkl`) — Ratio Target + Seasonal Trailing Ratios + Monotone Constraints:**
  - Trains on `y = actual_vendor_spend_gbp / planned_service_cost_gbp` (`max_depth=2`, `n_estimators=180`, `reg_lambda=5.0`), adding closed-history `planned_units_ratio_to_12m` and `actual_to_plan_12m`, with positive monotone constraints on `planned_service_units`, `contract_rate_gbp`, and `planned_service_cost_gbp`.
  - Reconstructs `predicted_gbp = raw_pred * planned_service_cost_gbp` so volume, local rate, and FX changes are 100% strictly monotonic and extrapolate cleanly without hitting a tree ceiling.

## Validation & 2025 Holdout Results (vs. Naive Baseline)

| Dataset | 5-Fold Val MAE (Old → New) | 2025 Holdout MAE (Old → New) | 2025 Naive Baseline MAE | 2025 Holdout RMSE (Old → New) | 2025 R² |
| --- | ---: | ---: | ---: | ---: | ---: |
| **OPEX** | £49,847 → **£43,297** | £31,336 → **£29,742** | £45,511 | £42,889 → **£39,315** | **0.9962** |
| **Vendor** | £8,148 → **£7,907** | £10,132 → **£9,623** | £9,641 | £14,121 → **£13,185** | **0.9588** |

Both upgraded XGBoost models now **beat the 2025 naive baseline** on MAE and RMSE.

## Scenario Audit & Extrapolation Verification

- **Passed (100% directional, 0 opposite cases):** `planned_headcount`, `avg_salary_gbp` (OPEX); `planned_service_units`, `contract_unit_rate_local`, `fx_to_gbp` (Vendor).
- **Limited (flagged with warnings at inference):** `inflation_rate_pct` (OPEX), `supplier_inflation_pct` (Vendor).
- **Excluded / Unused:** `monthly_opex_budget_gbp`, `monthly_vendor_budget_gbp`, `inflation_pass_through_pct`.
- **Latest-origin (Dec 2025) extrapolation checks:**
  - IT (`CC01`) +10% `planned_headcount` over 6 months → **+6.21%** total OPEX (realistic payroll share scaling).
  - Nexa (`V001`) +15% `planned_service_units` over 3 months → **+14.99%** spend (fixed from −0.12% ceiling collapse).

## Runtime Artifacts

- [opex_xgboost.pkl](../pickle/opex_xgboost.pkl), [vendor_xgboost.pkl](../pickle/vendor_xgboost.pkl), and [model_registry.json](../pickle/model_registry.json) — verified with 100% reload parity across all 12 horizons and SHA-256 checksum validation in [forecasting.py](../forecasting.py).
