# GSK Model Review and Inference Handoff

One fitted **XGBoost Regressor** (`xgboost.XGBRegressor`) inside a standard scikit-learn `Pipeline` serves each dataset across horizons `1..12`. See the executed [02_model_development.ipynb](../notebooks/02_model_development.ipynb) and [model_registry.json](../pickle/model_registry.json).

## Model Formulations

Both pipelines use `ColumnTransformer(...).set_output(transform="pandas")` + `OneHotEncoder` + `XGBRegressor(tree_method="hist", monotone_constraints={...})`:

- **OPEX (`opex_xgboost.pkl`) — Residual Target + Monotone Constraints:**
  - Trains on `y = actual_opex_gbp - planned_payroll_gbp` (`max_depth=3`, `n_estimators=200`, `reg_lambda=5.0`), with positive monotone constraints on `planned_headcount`, `avg_salary_gbp`, and `planned_payroll_gbp`.
  - Reconstructs `predicted_gbp = raw_pred + planned_payroll_gbp` so headcount and salary scenarios scale smoothly past the 2020–2024 training range.
- **Vendor (`vendor_xgboost.pkl`) — Ratio Target + Seasonal Trailing Ratios + Monotone Constraints:**
  - Trains on `y = actual_vendor_spend_gbp / planned_service_cost_gbp` (`max_depth=2`, `n_estimators=180`, `reg_lambda=5.0`), adding closed-history `planned_units_ratio_to_12m` and `actual_to_plan_12m`, with positive monotone constraints on `planned_service_units`, `contract_rate_gbp`, and `planned_service_cost_gbp`.
  - Reconstructs `predicted_gbp = raw_pred * planned_service_cost_gbp` so volume, local rate, and FX changes are monotonic and extrapolate cleanly without hitting a tree ceiling.

## Validation and 2025 Holdout Results

| Dataset | Model | 5-fold validation MAE | 2025 MAE | 2025 naive MAE | 2025 RMSE | 2025 R² |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| OPEX | Raw target | £49,308 | £31,944 | £45,511 | £42,877 | 0.9954 |
| OPEX | **Residual + monotone (used)** | £43,210 | £29,742 | £45,511 | £39,315 | 0.9962 |
| Vendor | Raw target | £7,848 | £9,049 | £9,641 | £12,839 | 0.9609 |
| Vendor | **Ratio + monotone (used)** | £7,911 | £9,623 | £9,641 | £13,185 | 0.9588 |

The OPEX model is clearly better than both alternatives. The vendor model is slightly less accurate than the raw-target version and about level with the naive baseline on MAE. It is used because its scenario responses to volume, rate and FX are consistent.

## Scenario and Extrapolation Checks

- **Passed (100% directional, 0 opposite cases):** `planned_headcount`, `avg_salary_gbp` (OPEX); `planned_service_units`, `contract_unit_rate_local`, `fx_to_gbp` (Vendor).
- **Limited (flagged with warnings at inference):** `inflation_rate_pct` (OPEX), `supplier_inflation_pct` (Vendor).
- **Excluded / Unused:** `monthly_opex_budget_gbp`, `monthly_vendor_budget_gbp`, `inflation_pass_through_pct`.
- **Latest-origin (Dec 2025) extrapolation checks:**
  - IT (`CC01`) +10% `planned_headcount` over 6 months → **+6.21%** total OPEX (realistic payroll share scaling).
  - Nexa (`V001`) +15% `planned_service_units` over 3 months → **+14.99%** spend (fixed from −0.12% ceiling collapse).

## Runtime Artifacts

- [opex_xgboost.pkl](../pickle/opex_xgboost.pkl), [vendor_xgboost.pkl](../pickle/vendor_xgboost.pkl), and [model_registry.json](../pickle/model_registry.json) — verified with 100% reload parity across all 12 horizons and SHA-256 checksum validation in [forecasting.py](../forecasting.py).
