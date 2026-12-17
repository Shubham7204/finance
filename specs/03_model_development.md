# Model Development

1. Read `01_project.md`, `02_eda.md` and `02_eda_findings.md`. Use the dataset configuration and chronological test cutoffs established in EDA.

2. Preprocess and engineer features independently for OPEX and vendor spend. Handle missing values, encode categorical features and retain valid outliers. Fit a separate preprocessing pipeline for each dataset. Avoid unnecessary transformations and keep the two inference paths usable independently.

3. Create entity-level lag, rolling, growth-rate and calendar features using information available at the prediction origin. For each dataset, generate examples with integer `forecast_horizon` values from 1 to 12. The direct label is that entity's target at the exact calendar month `origin + forecast_horizon`. Use origin-available plans and contractual inputs only when their availability can be established. Document the time semantics and leakage exclusions for each feature.

4. Fit one `XGBRegressor` per dataset on pooled horizons, forecasting `actual_opex_gbp` by `cost_center_id` and `actual_vendor_spend_gbp` by `vendor_id`. Use the last observed target at or before the origin as a simple evaluation baseline for all horizons. Keep the baseline out of deployed inference.

5. Use expanding-window backtesting independently for each dataset. Fit preprocessing within each fold and admit training rows only when their label month is observable by the validation origin. Use the same origins, entities, horizons and eligible labels for model and baseline scoring. Preserve the chronological test periods for final evaluation.

6. Report MAE, RMSE and R² by dataset and horizon, with the evaluation baseline and sample counts. Use validation results aggregated across horizons for any XGBoost tuning, refit one selected configuration per dataset on eligible development data and score both models on their chronological holdouts. Report unavailable metrics where the evaluation sample cannot support them.

7. Extract native XGBoost feature importance directly from each fitted model (including `forecast_horizon` when used), without relying on separate runtime report CSVs. Evaluate the contribution of historical, business and economic feature groups by horizon using validation results. Do not use SHAP or LIME.

8. Save only the essential runtime artifacts under `pickle/`: the two fitted `.pkl` pipelines (each with its fitted preprocessing) and a single `model_registry.json` containing each dataset's artifact path, checksum, entity, target, date, supported horizons, feature schema, scenario inputs and training ranges. Do not keep unneeded audit CSVs under `pickle/` for runtime use. Use the registry as the single source of truth so dataset schemas are not duplicated in code.

9. Provide lean, independent inference that constructs only the features required by the selected model from historical data, entity, origin and requested horizon, with cached model loading, validated optional scenario overrides and no separate future-input CSV. Support absolute, percentage and delta overrides where applicable, enforce physical bounds and reject excluded/unused levers, and surface out-of-range or limited-support caveats as structured warnings rather than hardcoding rigid business policies inside the ML layer. Keep realized history fixed and return the model, entity, origin, target month, horizon and monthly predicted amount in GBP. For cumulative requests, predict each requested month from the same origin and sum those monthly values.

10. Create and execute `notebooks/02_model_development.ipynb` with separate OPEX and vendor sections, baseline evaluation, forecast visualizations, residual analysis and conclusions. Record the inference and artifact handoff in `specs/03_model_development_findings.md`, including scenario limitations and how to interpret the two models together.

11. Reload both `.pkl` files from trusted local files and verify each model's independent predictions at every integer horizon from 1 to 12 without retraining. Verify export parity, missing-input behavior, rejected horizons, valid feature changes, and cumulative totals against the underlying monthly forecasts. Ensure the future agent can use the inference interfaces and registry. Do not implement LangGraph or Streamlit at this stage.
