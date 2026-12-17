# GSK EDA findings

The [executed EDA notebook](../notebooks/01_eda.ipynb) analyzes departmental OPEX and vendor spend separately. These are supplied proof-of-concept extracts. Their source system, generation method and publication times are undocumented. Confirm provenance and input availability before relying on forecasts or scenario responses for business decisions.

## Chronological split

| Dataset | Entity and target | Development, Jan 2020–Dec 2024 | Holdout, Jan–Dec 2025 |
| --- | --- | ---: | ---: |
| OPEX | `cost_center_id`, `actual_opex_gbp` | 480 rows across 8 cost centers | 96 keys across 8 cost centers |
| Vendor spend | `vendor_id`, `actual_vendor_spend_gbp` | 1,440 rows across 24 vendors | 288 keys across 24 vendors |

Both panels have valid month-start keys, with every expected month present and no duplicate entity-month keys. Only dates and entity keys from the holdout were read into the analysis. Use December 2024 as the common final evaluation origin and score horizons 1–12 against their exact 2025 target months.

## OPEX

- **Quality.** The panel has 24 columns. The only missing value is `workload_index` for `CC08` in July 2023. Development checks found zero exact duplicates, infinite values, headcount balance mismatches or violations of the checked count, amount, index and attrition bounds. The within-cost-center 1.5×IQR rule found zero target outliers. Retain the missing-workload row and use native missing handling or an origin-safe fallback fitted within each fold.
- **Spend behavior.** Median monthly cost-center OPEX is £1.29m. Average total monthly OPEX rose from £8.83m in 2020 to £12.15m in 2024. Median within-center target autocorrelation is 0.97 at one month and 0.95 at 12 months. The median month-of-year index spans 95.38 in January to 106.91 in December. Within-year growth can contribute to that pattern, so verify the value of calendar features in chronological validation.
- **Drivers and timing.** Same-month correlations with spend are 0.99 for budget, 0.91 for planned headcount, 0.74 for salary, 0.27 for workload and 0.08 for inflation. Median one-month lag correlations within cost centers reach 0.97 for planned headcount, 0.96 for salary and 0.64 for workload. Common trends and cost-center scale can contribute to these associations. Prioritize historical target lags and trailing averages, then test origin-known headcount, salary, budget, workload and inflation. Use realized hires, exits, attrition, closing headcount and expense components only after their month has closed and the values are available. Payroll and vendor expense are components of the target. Keep `cost_center` for display, use `cost_center_id` as the entity key and omit the constant `operating_country` from modeling features.

## Vendor spend

- **Quality.** The panel has 29 source columns. `V017` is missing `prior_quality_score` in May–July 2022, and `V002` is missing `prior_on_time_delivery_pct` in March 2024. Development checks found zero exact duplicates, infinite values, invalid renewal or approval values, rate or FX violations, or observed capacity overruns. Keep the four rows and handle missing quality inputs as missing in the model. Qualify supplier comparisons when these metrics are unavailable. Seven target observations fall outside within-vendor 1.5×IQR bounds. Retain them and check their residuals during validation.
- **Spend behavior.** Median monthly spend per vendor is £86.2k. Average total monthly vendor spend rose from £1.97m in 2020 to £2.76m in 2024. Median within-vendor target autocorrelation is 0.78 at one month and 0.68 at 12 months. The median seasonal index is low in January (86.67) and peaks in October (104.99). Test calendar effects alongside trend and lag features.
- **Drivers and timing.** Planned units have a same-month correlation of 0.95–0.98 with spend within each service group and unit. Median within-vendor correlations with one-month lagged GBP unit rate, budget and planned units are 0.84, 0.80 and 0.65, respectively. Model target lags and trailing averages, test known service plans and convert local rates with `contract_unit_rate_local × fx_to_gbp`. Evaluate rates and volumes in their service context. Use actual service units and spend only from available closed months. Treat `vendor_name` and `service_description` as display labels. Approval is constant in development and serves as a comparison rule.

## Modeling handoff

- Use a separate preprocessing pipeline and XGBoost model per dataset. Fit preprocessing inside each expanding validation fold. Retain historical rows for lag calculations and match targets to exact calendar months. Pool examples across horizons 1–12 and admit training labels only when observable by the validation origin.
- Start with the latest known target, 3-, 6- and 12-month history, trailing means, growth and calendar features. Compare feature groups and the last-observed baseline on the same chronological folds. Assess MAE, RMSE and R² by dataset and horizon and check errors by entity and spending level.
- The CSV rows do not establish when plans, budgets, index values or contract changes were known. Use values available by the origin, lag inputs with uncertain reporting dates, and require dated snapshots to use known future plans. Record scenario inputs and their units. Align inference overrides with the feature timing and units used in training. Treat scenario outputs as conditional estimates from proof-of-concept data.

## Vendor comparisons and OPEX overlap

- Each of the eight service groups has three vendors, and vendor-to-cost-center, service-group and unit mappings are stable in development. In December 2024, 20 of 48 directed pairs within the same cost center, service group and unit pass the full-transfer capacity screen. The screen subtracts the alternative's own planned volume from its stated capacity. All 48 pairs have an approved alternative and both quality metrics at that snapshot. Switching costs range from £8,928 to £57,660.
- Compare the same service demand at equivalent volumes and units. Check quality and on-time delivery against business thresholds, confirm available capacity, and assess GBP pricing, renewal timing, escalation, inflation pass-through and switching costs. The extracts lack dated commitments, contract expiry dates, notice periods, minimum volumes, termination terms and service-level thresholds. Treat the capacity screen as provisional. Attribute any one-time switching cost to its applicable month.
- All 480 development cost-center months reconcile to the penny. Summed vendor `actual_vendor_spend_gbp` equals OPEX `vendor_expense_gbp`, and the five recorded expense components sum to `actual_opex_gbp`. There are no unmatched keys. Vendor expense represents 22.8% of development OPEX. Use a common forecast origin and apply the net vendor scenario change once to each affected cost center and month. Compute cumulative spend by summing the adjusted monthly forecasts.
