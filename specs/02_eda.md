# Exploratory Data Analysis

1. Read `01_project.md` and load both configured CSVs. Analyze them separately in `notebooks/01_eda.ipynb` with dedicated OPEX and vendor sections. Document each dataset's structure, feature types, target, entity grain and business context.

2. For each dataset, analyze missing and invalid values, duplicates, cardinality and descriptive statistics. Check monthly frequency, gaps, coverage by entity and uniqueness of `(cost_center_id, month)` for OPEX and `(vendor_id, month)` for vendor spend. Validate units, date parsing and relevant business bounds.

3. Reserve an untouched chronological test period for each dataset before model-guiding analysis. Use dates and entity keys to define the split. Align the periods where coverage permits, retain enough future months to evaluate horizons 1 to 12, and document the cutoffs. Use development data for the remaining EDA and report each dataset's coverage separately.

4. Perform univariate, bivariate and multivariate analysis separately using relevant distributions, box plots, correlations and feature-target visualizations. Examine OPEX relationships with headcount, salaries, budgets, workload and inflation. Examine vendor spend relationships with contract rates, FX, budgets, service units and supplier characteristics.

5. Analyze entity-level trends, seasonality, rolling statistics, autocorrelation and lagged feature relationships for each target. Preserve temporal continuity if sampling is required.

6. Identify relevant features, redundant columns, potential leakage, outliers and feature engineering opportunities separately. Record when each input becomes available. Exclude target-month realized values such as actual hires, closing headcount, realized expense components and actual service units from origin-time inputs. Assess historical lags and distinguish confirmed plans and contract terms from future values that require assumptions. Justify any exclusions and keep the source CSVs unchanged.

7. Use development data to validate the relationship between the datasets without merging their modeling inputs. Aggregate `actual_vendor_spend_gbp` by `cost_center_id` and `month`, reconcile it to OPEX `vendor_expense_gbp`, and check how `vendor_expense_gbp` contributes to `actual_opex_gbp`. Report mapping gaps and differences. Review `service_group_id`, `service_unit`, quality, capacity and contract fields for equivalent-volume vendor comparisons and identify any missing eligibility or contractual information.

8. Execute `notebooks/01_eda.ipynb` with meaningful visualizations and findings for both datasets. Document the provenance and limitations of the proof-of-concept data, including any synthetic data.

9. Record data quality, splits, preprocessing, feature recommendations and modeling suggestions by dataset in `specs/02_eda_findings.md` for `03_model_development.md`. Include the reconciliation and vendor comparison findings. Do not train models at this stage.
