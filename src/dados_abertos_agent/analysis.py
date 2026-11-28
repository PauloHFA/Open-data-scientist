from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

from dados_abertos_agent.adversarial import adversarial_review
from dados_abertos_agent.catalog import load_table
from dados_abertos_agent.preregistration import HYPOTHESES, verify_preregistration

MIN_SMALL_NUMBER_COUNT = 10


def empirical_bayes_rates(cases: pd.Series, population: pd.Series) -> pd.Series:
    """Suavizacao Empirical Bayes (Marshall) para taxas em municipios pequenos (por 100 mil)."""
    c = pd.to_numeric(cases, errors="coerce").astype(float)
    p = pd.to_numeric(population, errors="coerce").astype(float)
    total_pop = float(p.sum())
    if total_pop <= 0 or len(p) == 0:
        return pd.Series(np.nan, index=cases.index)

    raw_rate = c / p
    global_rate = float(c.sum()) / total_pop
    mean_pop = float(p.mean())
    weighted_var = float(((p * (raw_rate - global_rate) ** 2).sum()) / total_pop)
    prior_var = max(0.0, weighted_var - (global_rate / mean_pop))

    if prior_var <= 0.0:
        return pd.Series(global_rate * 100_000.0, index=cases.index, dtype=float)

    weights = prior_var / (prior_var + (global_rate / p))
    smoothed = (weights * raw_rate + (1.0 - weights) * global_rate) * 100_000.0
    return smoothed.astype(float)


def count_suppressed(path: str | Path, min_count: int = MIN_SMALL_NUMBER_COUNT) -> int:
    raw = load_table(path)
    if "dengue_casos" not in raw.columns:
        return 0
    cases = pd.to_numeric(raw["dengue_casos"], errors="coerce")
    if "populacao" in raw.columns:
        pop = pd.to_numeric(raw["populacao"], errors="coerce")
        valid = (pop > 0) & cases.notna()
        return int((valid & (cases < min_count)).sum())
    return int((cases.notna() & (cases < min_count)).sum())


def prepare_frame(path: str | Path, min_count: int = MIN_SMALL_NUMBER_COUNT) -> pd.DataFrame:
    frame = load_table(path).copy()
    required = {"municipio", "populacao", "dengue_casos"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Colunas obrigatorias ausentes: {sorted(missing)}")

    frame["populacao"] = pd.to_numeric(frame["populacao"], errors="coerce")
    frame["dengue_casos"] = pd.to_numeric(frame["dengue_casos"], errors="coerce")
    frame = frame[(frame["populacao"] > 0) & frame["dengue_casos"].notna()].copy()

    frame["small_number_suppressed"] = frame["dengue_casos"] < min_count
    frame.loc[frame["small_number_suppressed"], "dengue_casos"] = np.nan
    frame = frame.dropna(subset=["dengue_casos"]).copy()

    frame["dengue_rate"] = frame["dengue_casos"] * 100_000.0 / frame["populacao"]
    frame["dengue_rate_eb"] = empirical_bayes_rates(frame["dengue_casos"], frame["populacao"])
    return frame


def fit_model(
    frame: pd.DataFrame,
    exposure: str,
    *,
    outcome: str = "dengue_rate",
    cov_type: str = "nonrobust",
) -> dict:
    needed = {outcome, exposure}
    missing = needed.difference(frame.columns)
    if missing:
        raise ValueError(f"Variaveis ausentes: {sorted(missing)}")

    work = frame.copy()
    raw_covariates: list[str] = []
    covariates_used: list[str] = []

    if "renda" in work.columns:
        work["renda"] = pd.to_numeric(work["renda"], errors="coerce")
        if work["renda"].dropna().nunique() > 1:
            raw_covariates.append("renda")
            covariates_used.append("renda")

    if "populacao" in work.columns:
        work["populacao"] = pd.to_numeric(work["populacao"], errors="coerce")
        valid_pop = work["populacao"].dropna()
        if len(valid_pop) > 0 and (valid_pop > 0).all() and valid_pop.nunique() > 1:
            raw_covariates.append("populacao")
            covariates_used.append("log_populacao")

    work[exposure] = pd.to_numeric(work[exposure], errors="coerce")
    work[outcome] = pd.to_numeric(work[outcome], errors="coerce")

    drop_cols = list(needed.union(raw_covariates))
    model_frame = work.dropna(subset=drop_cols).copy()
    if "log_populacao" in covariates_used:
        model_frame["log_populacao"] = np.log(model_frame["populacao"])

    design_cols = [exposure, *covariates_used]
    if len(model_frame) <= len(design_cols) + 1:
        raise ValueError(
            f"Observacoes insuficientes para ajuste ({len(model_frame)} linhas para {len(design_cols)} preditores)"
        )

    x = sm.add_constant(model_frame[design_cols], has_constant="add")
    model = sm.OLS(model_frame[outcome], x).fit(cov_type=cov_type)
    ci = model.conf_int().loc[exposure]
    return {
        "n": int(model.nobs),
        "coefficient": float(model.params[exposure]),
        "p_value": float(model.pvalues[exposure]),
        "ci_low": float(ci.iloc[0]),
        "ci_high": float(ci.iloc[1]),
        "r_squared": float(model.rsquared),
        "covariates_used": covariates_used,
        "cov_type": cov_type,
    }


def compute_bh_adjusted(
    current_id: str,
    current_p: float,
    existing_records: list[dict],
    *,
    alpha: float = 0.05,
) -> tuple[float, dict[str, float]]:
    """Calcula p-valores ajustados por Benjamini-Hochberg sobre toda a familia de hipoteses."""
    p_map: dict[str, float] = {}
    for item in existing_records:
        hid = item.get("hypothesis_id")
        if not hid:
            continue
        raw_p = item.get("p_value_raw", item.get("p_value_adjusted"))
        if raw_p is not None:
            p_map[hid] = float(raw_p)
    p_map[current_id] = float(current_p)

    ids = list(p_map.keys())
    pvals = [p_map[hid] for hid in ids]
    _, adjusted, _, _ = multipletests(pvals, alpha=alpha, method="fdr_bh")
    adjusted_map = {hid: float(adj) for hid, adj in zip(ids, adjusted)}
    return adjusted_map[current_id], adjusted_map


def run_investigation(
    data_path: str | Path,
    hypothesis_name: str,
    output_dir: str | Path,
    *,
    preregistration: dict | None = None,
    seed: int = 42,
) -> dict:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    prereg = preregistration
    if prereg is None:
        prereg_file = output / f"{hypothesis_name}.json"
        if prereg_file.exists():
            prereg = json.loads(prereg_file.read_text(encoding="utf-8"))

    if prereg is not None:
        verify_preregistration(prereg, data_path)
        spec = prereg
        effective_seed = int(prereg.get("seed", seed))
        expected_sha256 = prereg.get("data_sha256")
    else:
        if hypothesis_name not in HYPOTHESES:
            raise ValueError(f"Hipotese desconhecida: {hypothesis_name}")
        spec = HYPOTHESES[hypothesis_name]
        effective_seed = int(seed)
        expected_sha256 = None

    np.random.seed(effective_seed)

    alpha = float(spec.get("alpha", 0.05))
    exposure = spec["exposure"]
    expected_direction = spec.get("expected_direction")

    suppressed_count = count_suppressed(data_path)
    frame = prepare_frame(data_path)
    primary = fit_model(frame, exposure)

    threshold = frame["dengue_rate"].quantile(0.95)
    sensitivity_frame = frame[frame["dengue_rate"] < threshold]
    sensitivity = fit_model(sensitivity_frame, exposure)

    smoothed = fit_model(frame, exposure, outcome="dengue_rate_eb")

    memory_path = output / "hypothesis_memory.json"
    existing_records = (
        json.loads(memory_path.read_text(encoding="utf-8"))
        if memory_path.exists()
        else []
    )
    p_adjusted, family_adjusted = compute_bh_adjusted(
        hypothesis_name,
        primary["p_value"],
        existing_records,
        alpha=alpha,
    )

    adversarial = adversarial_review(
        data_path,
        exposure,
        primary,
        expected_direction=expected_direction,
        alpha=alpha,
        expected_sha256=expected_sha256,
    )

    sign_primary = int(np.sign(primary["coefficient"]))
    sign_sensitivity = int(np.sign(sensitivity["coefficient"]))
    sign_smoothed = int(np.sign(smoothed["coefficient"]))
    direction_matches = (
        sign_primary == int(expected_direction)
        if expected_direction is not None
        else sign_primary != 0
    )

    robust = bool(
        p_adjusted < alpha
        and direction_matches
        and sign_primary == sign_sensitivity
        and sign_primary == sign_smoothed
        and sign_primary != 0
        and adversarial["confirmed"]
    )
    evidence = "robusto" if robust else "exploratorio"

    result = {
        "hypothesis_id": hypothesis_name,
        "analyzed_at": datetime.now(timezone.utc).isoformat(),
        "seed": effective_seed,
        "alpha": alpha,
        "expected_direction": expected_direction,
        "direction_matches": direction_matches,
        "evidence": evidence,
        "primary": primary,
        "sensitivity": sensitivity,
        "smoothed": smoothed,
        "p_value_raw": primary["p_value"],
        "p_value_adjusted": p_adjusted,
        "multiple_testing_family_size": len(family_adjusted),
        "small_numbers_suppressed": suppressed_count,
        "adversarial": adversarial,
    }

    (output / f"{hypothesis_name}-result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return result


__all__ = [
    "MIN_SMALL_NUMBER_COUNT",
    "adversarial_review",
    "compute_bh_adjusted",
    "count_suppressed",
    "empirical_bayes_rates",
    "fit_model",
    "prepare_frame",
    "run_investigation",
]
