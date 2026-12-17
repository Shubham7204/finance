import hashlib
import json
import pickle
from functools import lru_cache
from numbers import Real
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATE = "month"
HORIZON = "forecast_horizon"
HORIZONS = tuple(range(1, 13))
DERIVED = {"planned_payroll_gbp", "contract_rate_gbp", "planned_service_cost_gbp"}
CONTRACT_RATE = "contract_unit_rate_local"
VALID_OVERRIDE_MODES = {"set", "percent", "delta"}


def _resolve_dir(path: str | Path) -> Path:
    return Path(path).resolve()


@lru_cache(maxsize=8)
def _load_registry_cached(artifact_dir: Path) -> dict:
    return json.loads((artifact_dir / "model_registry.json").read_text(encoding="utf-8"))


def load_registry(artifact_dir: str | Path = ROOT / "pickle") -> dict:
    return _load_registry_cached(_resolve_dir(artifact_dir))


@lru_cache(maxsize=16)
def _load_forecaster_cached(dataset: str, artifact_dir: Path):
    models = _load_registry_cached(artifact_dir)["models"]
    if dataset not in models:
        raise ValueError(f"Unknown dataset {dataset!r}. Choose from {sorted(models)}.")
    entry = models[dataset]
    path = (artifact_dir / entry["path"]).resolve()
    if path.parent != artifact_dir or path.suffix != ".pkl" or entry["supported_horizons"] != list(HORIZONS):
        raise ValueError(f"Invalid {dataset} model registry entry.")
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != entry["sha256"]:
        raise ValueError(f"{dataset} model does not match the registry checksum.")
    return pickle.loads(content), entry


def load_forecaster(dataset: str, artifact_dir: str | Path = ROOT / "pickle"):
    return _load_forecaster_cached(dataset, _resolve_dir(artifact_dir))


@lru_cache(maxsize=16)
def _native_importance_cached(dataset: str, artifact_dir: Path) -> tuple[dict, ...]:
    pipe, entry = _load_forecaster_cached(dataset, artifact_dir)
    pre, booster = pipe.steps[0][1], pipe.steps[-1][1].get_booster()
    gains = booster.get_score(importance_type="total_gain")
    splits = booster.get_score(importance_type="weight")
    categories = [f["name"] for f in entry["input_schema"] if f["type"] == "category"]
    agg = {f["name"]: [0.0, 0] for f in entry["input_schema"]}

    for idx, raw_name in enumerate(pre.get_feature_names_out()):
        col_name = raw_name.split("__", 1)[-1]
        gain = gains.get(raw_name, gains.get(col_name, gains.get(f"f{idx}", 0.0)))
        split = splits.get(raw_name, splits.get(col_name, splits.get(f"f{idx}", 0)))

        src = col_name
        for cat in categories:
            if src.startswith(f"{cat}_"):
                src = cat
                break
        if src in agg:
            agg[src][0] += float(gain)
            agg[src][1] += int(split)

    total = sum(g for g, _ in agg.values()) or 1.0
    ranked = sorted(
        [{"feature": f, "gain_share": g / total, "split_count": s} for f, (g, s) in agg.items()],
        key=lambda row: row["gain_share"],
        reverse=True,
    )
    return tuple(ranked)


def native_importance(dataset: str, artifact_dir: str | Path = ROOT / "pickle") -> list[dict]:
    return [dict(item) for item in _native_importance_cached(dataset, _resolve_dir(artifact_dir))]


def month_start(value) -> pd.Timestamp:
    month = pd.Timestamp(value)
    if pd.isna(month) or month.tz is not None or month.day != 1 or month != month.normalize():
        raise ValueError("Supply a month start such as 2024-12-01.")
    return month


def check_horizon(horizon) -> None:
    if isinstance(horizon, bool) or not isinstance(horizon, (int, np.integer)) or horizon not in HORIZONS:
        raise ValueError("Forecast horizon must be an integer from 1 to 12 months.")


def _snapshot_columns(entry: dict) -> tuple[list[str], set[str]]:
    cols, cats = [], set()
    for field in entry["input_schema"]:
        if field.get("availability") == "previous calendar month":
            name = field["name"]
            if name not in DERIVED:
                cols.append(name)
            if field["type"] == "category":
                cats.add(name)
    if any(f["name"] == "contract_rate_gbp" for f in entry["input_schema"]) and "contract_unit_rate_local" not in cols:
        cols.append("contract_unit_rate_local")
    return cols, cats


def read_history(dataset: str, *, end=None, data_dir: str | Path = ROOT / "data",
                 artifact_dir: str | Path = ROOT / "pickle") -> pd.DataFrame:
    entry = load_registry(artifact_dir)["models"].get(dataset)
    if entry is None:
        raise ValueError(f"Unknown dataset {dataset!r}.")
    path = Path(data_dir) / Path(entry["dataset_path"]).name
    frame = pd.read_csv(path, parse_dates=[DATE], dtype={entry["entity_column"]: "string"})
    if end is not None:
        frame = frame.loc[frame[DATE].le(month_start(end))].copy()
    return frame


def _carry_forward_contract_rate(rows: pd.DataFrame, panel: pd.DataFrame, entity: str) -> dict[str, float]:
    if CONTRACT_RATE not in rows:
        return {}
    filled = {}
    for idx in rows.index[rows[CONTRACT_RATE].isna()]:
        name, origin = rows.at[idx, entity], rows.at[idx, DATE]
        known = panel.loc[name, CONTRACT_RATE]
        known = known[known.index < origin].dropna()
        if not known.empty:
            rows.at[idx, CONTRACT_RATE] = filled[name] = float(known.iloc[-1])
    return filled


def prepare_origin(history: pd.DataFrame, dataset: str, origin, entity_ids=None,
                   artifact_dir: str | Path = ROOT / "pickle") -> pd.DataFrame:
    _, entry = load_forecaster(dataset, artifact_dir)
    entity, target = entry["entity_column"], entry["target_column"]
    snap_cols, cat_cols = _snapshot_columns(entry)
    schema_names = {f["name"] for f in entry["input_schema"]}
    origin = month_start(origin)

    required = [DATE, entity, target, *snap_cols]
    if missing := set(required).difference(history.columns):
        raise ValueError(f"Missing {dataset} history columns: {sorted(missing)}")

    frame = history.loc[:, required].copy()
    frame[DATE] = pd.to_datetime(frame[DATE], errors="raise")
    if frame.empty or origin < frame[DATE].min() or origin > frame[DATE].max():
        raise ValueError("Forecast origin must fall within the supplied history.")

    frame = frame.loc[frame[DATE].le(origin)].copy()
    frame[entity] = frame[entity].astype("string").str.strip()
    if frame.duplicated([entity, DATE]).any():
        raise ValueError(f"Duplicate {entity}-month keys in {dataset} history.")

    for col in (target, *snap_cols):
        if col in cat_cols:
            vals = frame[col].astype("string").str.strip().replace("", pd.NA)
            frame[col] = vals.astype(object).where(vals.notna(), np.nan)
        else:
            frame[col] = pd.to_numeric(frame[col], errors="raise").astype(float)

    months = pd.date_range(frame[DATE].min(), origin, freq="MS")
    keys = pd.MultiIndex.from_product([frame[entity].unique(), months], names=[entity, DATE])
    panel = frame.set_index([entity, DATE]).reindex(keys)

    features = panel[snap_cols].groupby(level=entity).shift(1)
    by_entity = panel[target].groupby(level=entity)
    has_obs = by_entity.ffill().notna()

    if "actual_mean_12m_gbp" in schema_names:
        features["actual_mean_12m_gbp"] = by_entity.transform(lambda s: s.rolling(12, min_periods=12).mean())

    if "planned_units_ratio_to_12m" in schema_names:
        prior_units = panel["planned_service_units"].groupby(level=entity).shift(1)
        rolling_units = prior_units.groupby(level=entity).transform(lambda s: s.rolling(12, min_periods=6).mean())
        features["planned_units_ratio_to_12m"] = prior_units / rolling_units.where(rolling_units > 0)

    if "actual_to_plan_12m" in schema_names:
        plan_cost = panel["planned_service_units"] * panel["contract_unit_rate_local"] * panel["fx_to_gbp"]
        prior_ratio = (panel[target] / plan_cost.where(plan_cost > 0)).groupby(level=entity).shift(1)
        features["actual_to_plan_12m"] = prior_ratio.groupby(level=entity).transform(lambda s: s.rolling(12, min_periods=6).mean())

    rows = features.loc[has_obs].reset_index()
    rows = rows.loc[rows[DATE].eq(origin)].copy()
    rows[entity] = rows[entity].astype(object)
    carried = _carry_forward_contract_rate(rows, panel, entity)
    angle = 2 * np.pi * (origin.month - 1) / 12
    rows["origin_month_sin"], rows["origin_month_cos"] = np.sin(angle), np.cos(angle)

    if entity_ids is not None and entity_ids != "all":
        requested = [entity_ids] if isinstance(entity_ids, str) else list(entity_ids)
        if not requested or len(set(requested)) != len(requested):
            raise ValueError("Supply at least one distinct entity ID.")
        if missing := set(requested).difference(rows[entity]):
            raise ValueError(f"No {dataset} history by {origin.date()} for: {sorted(map(str, missing))}.")
        rows = rows.set_index(entity).loc[requested].reset_index()
    if rows.empty:
        raise ValueError(f"No {dataset} observations available by {origin.date()}.")
    currency = dict(zip(rows[entity], rows.get("contract_currency", [])))
    rows.attrs["warnings"] = [
        f"{name}: contract rate is missing for the prior month; the last known rate ({rate:g} {currency[name]}) was used."
        for name, rate in carried.items() if name in set(rows[entity])
    ]
    return rows


def _apply_overrides(rows: pd.DataFrame, overrides: dict, entry: dict, mode: str = "set"):
    if mode not in VALID_OVERRIDE_MODES:
        raise ValueError(f"Invalid override_mode {mode!r}. Choose from {sorted(VALID_OVERRIDE_MODES)}.")

    rules = entry["scenario_inputs"]
    entity = entry["entity_column"]
    for field in overrides:
        rule = rules.get(field)
        if rule is None or rule.get("support") in ("excluded", "unused"):
            raise ValueError(f"{field!r} is not an editable scenario input for {entry['model_id']}.")

    modified = rows.copy()
    assumptions: dict[str, dict] = {}
    for idx, row in modified.iterrows():
        resolved = {}
        for field, raw in overrides.items():
            rule = rules[field]
            if raw is None:
                val = np.nan
                resolved[field] = None
            else:
                if isinstance(raw, bool) or not isinstance(raw, Real) or not np.isfinite(raw):
                    raise ValueError(f"{field} requires a finite number ({rule['unit']}) or null.")
                if mode == "set":
                    val = float(raw)
                else:
                    current = row[field]
                    if pd.isna(current):
                        raise ValueError(f"{field} has no prior-month value for {row[entity]} to apply {mode}.")
                    val = current * (1 + raw / 100.0) if mode == "percent" else current + raw
                    if rule["whole_number"] and np.isfinite(val):
                        val = float(round(val))
                if (
                    not np.isfinite(val)
                    or (rule["minimum"] is not None and val < rule["minimum"])
                    or (rule["maximum"] is not None and val > rule["maximum"])
                    or (rule["strictly_positive"] and val <= 0)
                    or (rule["whole_number"] and val % 1 != 0)
                ):
                    raise ValueError(f"{field}={val:g} violates allowed bounds ({rule['unit']}).")
                resolved[field] = val
            modified.at[idx, field] = val
        assumptions[str(row[entity])] = resolved
    return modified, assumptions


def with_horizon(rows: pd.DataFrame, horizon: int) -> pd.DataFrame:
    check_horizon(horizon)
    target = rows[DATE] + pd.DateOffset(months=int(horizon))
    angle = 2 * np.pi * (target.dt.month - 1) / 12
    out = rows.assign(
        forecast_horizon=int(horizon),
        target_month=target,
        target_month_sin=np.sin(angle),
        target_month_cos=np.cos(angle),
    )
    if {"planned_headcount", "avg_salary_gbp"} <= set(out.columns):
        out["planned_payroll_gbp"] = out["planned_headcount"] * out["avg_salary_gbp"]
    if {"contract_unit_rate_local", "fx_to_gbp"} <= set(out.columns):
        out["contract_rate_gbp"] = out["contract_unit_rate_local"] * out["fx_to_gbp"]
        if "planned_service_units" in out.columns:
            out["planned_service_cost_gbp"] = out["planned_service_units"] * out["contract_rate_gbp"]
    return out


def _collect_warnings(inputs: pd.DataFrame, overrides: dict, entry: dict) -> list[str]:
    warnings: list[str] = []
    rules = entry["scenario_inputs"]
    ranges = entry.get("scenario_training_ranges", {})
    entity_col = entry["entity_column"]

    for field in overrides:
        support = rules[field].get("support")
        if support in ("limited", "not_validated"):
            warnings.append(f"{field} has {support.replace('_', ' ')} scenario support.")
    if len(overrides) > 1:
        warnings.append("Joint multi-feature scenario responses are unvalidated.")

    check_fields = {f for f, v in overrides.items() if v is not None}
    for field in list(check_fields):
        check_fields.update(f for f in rules[field].get("model_features", ()) if f in DERIVED)

    for entity, group in inputs.groupby(entity_col):
        ent_ranges = ranges.get(str(entity), {})
        for field in sorted(check_fields):
            bounds = ent_ranges.get(field)
            if bounds and field in group.columns and group[field].notna().all():
                low, high = bounds
                val = float(group[field].iat[0])
                if not (low <= val <= high):
                    warnings.append(f"{entity}: {field}={val:g} is outside training range [{low:g}, {high:g}].")
    return warnings


def _reconstruct_gbp(raw_preds: np.ndarray, inputs: pd.DataFrame, entry: dict) -> np.ndarray:
    transform = entry.get("target_transform", "identity")
    base_col = entry.get("target_base_feature")
    if transform == "residual" and base_col:
        return raw_preds + inputs[base_col].to_numpy(dtype=np.float64)
    if transform == "ratio" and base_col:
        return raw_preds * inputs[base_col].to_numpy(dtype=np.float64)
    return raw_preds


def score_origin_rows(
    origin_rows: pd.DataFrame,
    dataset: str,
    horizons,
    *,
    overrides=None,
    override_mode: str = "set",
    artifact_dir: str | Path = ROOT / "pickle",
) -> pd.DataFrame:
    model, entry = load_forecaster(dataset, artifact_dir)
    rows = origin_rows
    assumptions, warnings = {}, list(origin_rows.attrs.get("warnings", []))
    if overrides:
        rows, assumptions = _apply_overrides(rows, overrides, entry, override_mode)

    inputs = pd.concat([with_horizon(rows, h) for h in horizons], ignore_index=True)
    if overrides:
        warnings += _collect_warnings(inputs, overrides, entry)

    columns = [f["name"] for f in entry["input_schema"]]
    raw_preds = model.predict(inputs[columns]).astype(np.float64)
    preds = _reconstruct_gbp(raw_preds, inputs, entry)
    if not np.isfinite(preds).all() or (preds < 0).any():
        raise ValueError(f"The {dataset} model returned invalid monthly spend.")

    result = (
        inputs[[entry["entity_column"], DATE, "target_month", HORIZON]]
        .rename(columns={DATE: "forecast_origin"})
        .assign(dataset=dataset, model_id=entry["model_id"], predicted_gbp=preds)
    )
    result.attrs["assumptions"] = assumptions
    result.attrs["warnings"] = warnings
    return result


def forecast_months(history, dataset: str, origin, horizons, *, entity_ids=None, overrides=None,
                    override_mode: str = "set", artifact_dir: str | Path = ROOT / "pickle") -> pd.DataFrame:
    origin = month_start(origin)
    if history is None:
        history = read_history(dataset, end=origin, artifact_dir=artifact_dir)
    rows = prepare_origin(history, dataset, origin, entity_ids, artifact_dir)
    return score_origin_rows(
        rows, dataset, horizons, overrides=overrides, override_mode=override_mode, artifact_dir=artifact_dir
    )


def predict_from_history(history, dataset: str, origin, horizon: int, *, entity_ids=None,
                         overrides=None, override_mode: str = "set", artifact_dir: str | Path = ROOT / "pickle"):
    return forecast_months(
        history, dataset, origin, (horizon,),
        entity_ids=entity_ids, overrides=overrides, override_mode=override_mode, artifact_dir=artifact_dir,
    )
