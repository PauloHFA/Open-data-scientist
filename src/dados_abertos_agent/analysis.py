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
from dados_abertos_agent.domains import DomainSpec, resolve_domain
from dados_abertos_agent.preregistration import HYPOTHESES, sha256, verify_preregistration

MIN_SMALL_NUMBER_COUNT = 10


def empirical_bayes_rates(
    cases: pd.Series,
    population: pd.Series,
    *,
    rate_scale: float = 100_000.0,
) -> pd.Series:
    """Suavizacao Empirical Bayes (Marshall) para taxas em municipios pequenos."""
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
        return pd.Series(global_rate * rate_scale, index=cases.index, dtype=float)

    weights = prior_var / (prior_var + (global_rate / p))
    smoothed = (weights * raw_rate + (1.0 - weights) * global_rate) * rate_scale
    return smoothed.astype(float)


def count_suppressed(
    path: str | Path,
    min_count: int | None = None,
    *,
    domain: str | DomainSpec = "dengue",
) -> int:
    dom = resolve_domain(domain)
    if dom.numerator_col is None:
        return 0
    threshold = dom.min_count if min_count is None else int(min_count)
    if threshold <= 0:
        return 0

    raw = load_table(path)
    if dom.numerator_col not in raw.columns:
        return 0
    cases = pd.to_numeric(raw[dom.numerator_col], errors="coerce")
    if dom.denominator_col and dom.denominator_col in raw.columns:
        pop = pd.to_numeric(raw[dom.denominator_col], errors="coerce")
        valid = (pop > 0) & cases.notna()
        return int((valid & (cases < threshold)).sum())
    return int((cases.notna() & (cases < threshold)).sum())


def prepare_frame(
    path: str | Path,
    min_count: int | None = None,
    *,
    domain: str | DomainSpec = "dengue",
) -> pd.DataFrame:
    dom = resolve_domain(domain)
    frame = load_table(path).copy()

    if dom.numerator_col is not None:
        required = {"municipio", dom.numerator_col}
        if dom.denominator_col:
            required.add(dom.denominator_col)
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"Colunas obrigatorias ausentes: {sorted(missing)}")

        threshold = dom.min_count if min_count is None else int(min_count)
        frame[dom.numerator_col] = pd.to_numeric(frame[dom.numerator_col], errors="coerce")
        if dom.denominator_col:
            frame[dom.denominator_col] = pd.to_numeric(frame[dom.denominator_col], errors="coerce")
            frame = frame[(frame[dom.denominator_col] > 0) & frame[dom.numerator_col].notna()].copy()
        else:
            frame = frame[frame[dom.numerator_col].notna()].copy()

        frame["small_number_suppressed"] = frame[dom.numerator_col] < threshold
        frame.loc[frame["small_number_suppressed"], dom.numerator_col] = np.nan
        frame = frame.dropna(subset=[dom.numerator_col]).copy()

        if dom.denominator_col:
            frame[dom.outcome_col] = frame[dom.numerator_col] * dom.rate_scale / frame[dom.denominator_col]
            frame[f"{dom.outcome_col}_eb"] = empirical_bayes_rates(
                frame[dom.numerator_col],
                frame[dom.denominator_col],
                rate_scale=dom.rate_scale,
            )
        else:
            frame[dom.outcome_col] = frame[dom.numerator_col].astype(float)
    else:
        required = {"municipio", dom.outcome_col}
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"Colunas obrigatorias ausentes: {sorted(missing)}")
        frame[dom.outcome_col] = pd.to_numeric(frame[dom.outcome_col], errors="coerce")
        if dom.denominator_col and dom.denominator_col in frame.columns:
            frame[dom.denominator_col] = pd.to_numeric(frame[dom.denominator_col], errors="coerce")
            frame = frame[(frame[dom.denominator_col] > 0) & frame[dom.outcome_col].notna()].copy()
        else:
            frame = frame[frame[dom.outcome_col].notna()].copy()
        frame["small_number_suppressed"] = False

    return frame


def _select_covariates(
    frame: pd.DataFrame,
    exposure: str,
    *,
    include_log_pop: bool = True,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    work = frame.copy()
    raw_covariates: list[str] = []
    covariates_used: list[str] = []

    if "renda" in work.columns and exposure != "renda":
        work["renda"] = pd.to_numeric(work["renda"], errors="coerce")
        if work["renda"].dropna().nunique() > 1:
            raw_covariates.append("renda")
            covariates_used.append("renda")

    if include_log_pop and "populacao" in work.columns and exposure != "populacao":
        work["populacao"] = pd.to_numeric(work["populacao"], errors="coerce")
        valid_pop = work["populacao"].dropna()
        if len(valid_pop) > 0 and (valid_pop > 0).all() and valid_pop.nunique() > 1:
            raw_covariates.append("populacao")
            covariates_used.append("log_populacao")

    return work, raw_covariates, covariates_used


def fit_model(
    frame: pd.DataFrame,
    exposure: str,
    *,
    outcome: str = "dengue_rate",
    cov_type: str = "nonrobust",
    cluster_col: str | None = None,
) -> dict:
    needed = {outcome, exposure}
    missing = needed.difference(frame.columns)
    if missing:
        raise ValueError(f"Variaveis ausentes: {sorted(missing)}")

    work, raw_covariates, covariates_used = _select_covariates(frame, exposure, include_log_pop=True)
    work[exposure] = pd.to_numeric(work[exposure], errors="coerce")
    work[outcome] = pd.to_numeric(work[outcome], errors="coerce")

    drop_cols = list(needed.union(raw_covariates))
    if cluster_col is not None:
        if cluster_col not in work.columns:
            raise ValueError(f"Coluna de cluster ausente: {cluster_col}")
        drop_cols.append(cluster_col)

    model_frame = work.dropna(subset=drop_cols).copy()
    if "log_populacao" in covariates_used:
        model_frame["log_populacao"] = np.log(model_frame["populacao"])

    design_cols = [exposure, *covariates_used]
    if len(model_frame) <= len(design_cols) + 1:
        raise ValueError(
            f"Observacoes insuficientes para ajuste ({len(model_frame)} linhas para {len(design_cols)} preditores)"
        )

    x = sm.add_constant(model_frame[design_cols], has_constant="add")
    if cluster_col is not None:
        fit_kwargs = {"cov_type": "cluster", "cov_kwds": {"groups": model_frame[cluster_col]}}
        effective_cov = f"cluster:{cluster_col}"
    else:
        fit_kwargs = {"cov_type": cov_type}
        effective_cov = cov_type

    ols = sm.OLS(model_frame[outcome], x)
    model = ols.fit(**fit_kwargs)
    ci = model.conf_int().loc[exposure]

    # Outlier / leverage diagnostic via Cook's distance on base OLS
    base_fit = ols.fit()
    cooks_d = base_fit.get_influence().cooks_distance[0]
    cooks_finite = cooks_d[np.isfinite(cooks_d)]
    max_cooks_d = float(np.max(cooks_finite)) if len(cooks_finite) else 0.0
    influential_count = int(np.sum(cooks_finite > (4.0 / len(model_frame))))

    return {
        "n": int(model.nobs),
        "coefficient": float(model.params[exposure]),
        "p_value": float(model.pvalues[exposure]),
        "ci_low": float(ci.iloc[0]),
        "ci_high": float(ci.iloc[1]),
        "r_squared": float(model.rsquared),
        "covariates_used": covariates_used,
        "cov_type": effective_cov,
        "max_cooks_d": max_cooks_d,
        "influential_count": influential_count,
    }


def fit_uf_fixed_effects(
    frame: pd.DataFrame,
    exposure: str,
    *,
    outcome: str = "dengue_rate",
) -> dict | None:
    """Ajusta OLS com efeitos fixos de UF (dummies estaduais) e erros robustos HC3."""
    if "uf" not in frame.columns or outcome not in frame.columns or exposure not in frame.columns:
        return None
    if frame["uf"].dropna().nunique() < 2:
        return None

    work, raw_covariates, covariates_used = _select_covariates(frame, exposure, include_log_pop=True)
    work[exposure] = pd.to_numeric(work[exposure], errors="coerce")
    work[outcome] = pd.to_numeric(work[outcome], errors="coerce")
    drop_cols = list({outcome, exposure, "uf"}.union(raw_covariates))
    model_frame = work.dropna(subset=drop_cols).copy()

    n_ufs = int(model_frame["uf"].nunique())
    if n_ufs < 2:
        return None

    if "log_populacao" in covariates_used:
        model_frame["log_populacao"] = np.log(model_frame["populacao"])

    dummies = pd.get_dummies(model_frame["uf"].astype(str), prefix="uf", drop_first=True, dtype=float)
    design = pd.concat([model_frame[[exposure, *covariates_used]], dummies], axis=1)
    if len(model_frame) <= design.shape[1] + 2:
        return None

    x = sm.add_constant(design, has_constant="add")
    try:
        model = sm.OLS(model_frame[outcome], x).fit(cov_type="HC3")
        ci = model.conf_int().loc[exposure]
    except Exception:
        return None

    return {
        "n": int(model.nobs),
        "n_ufs": n_ufs,
        "coefficient": float(model.params[exposure]),
        "p_value": float(model.pvalues[exposure]),
        "ci_low": float(ci.iloc[0]),
        "ci_high": float(ci.iloc[1]),
        "r_squared": float(model.rsquared),
        "covariates_used": [*covariates_used, "C(uf)"],
        "cov_type": "HC3",
    }


def fit_count_model(
    frame: pd.DataFrame,
    exposure: str,
    *,
    domain: str | DomainSpec = "dengue",
) -> dict:
    """Ajusta GLM Poisson com offset=log(populacao) e erros-padrao robustos HC3."""
    dom = resolve_domain(domain)
    num_col = dom.numerator_col or "dengue_casos"
    den_col = dom.denominator_col or "populacao"

    needed = {num_col, den_col, exposure}
    missing = needed.difference(frame.columns)
    if missing:
        raise ValueError(f"Variaveis ausentes para modelo de contagem: {sorted(missing)}")

    work, raw_covariates, covariates_used = _select_covariates(
        frame, exposure, include_log_pop=False
    )
    work[exposure] = pd.to_numeric(work[exposure], errors="coerce")
    work[num_col] = pd.to_numeric(work[num_col], errors="coerce")
    work[den_col] = pd.to_numeric(work[den_col], errors="coerce")

    drop_cols = list(needed.union(raw_covariates))
    model_frame = work.dropna(subset=drop_cols).copy()
    model_frame = model_frame[(model_frame[den_col] > 0) & (model_frame[num_col] >= 0)].copy()

    design_cols = [exposure, *covariates_used]
    if len(model_frame) <= len(design_cols) + 1:
        raise ValueError(f"Observacoes insuficientes para GLM Poisson ({len(model_frame)} linhas)")

    x = sm.add_constant(model_frame[design_cols], has_constant="add")
    offset = np.log(model_frame[den_col].astype(float))
    model = sm.GLM(
        model_frame[num_col].astype(float),
        x,
        family=sm.families.Poisson(),
        offset=offset,
    ).fit(cov_type="HC3")
    ci = model.conf_int().loc[exposure]
    coef = float(model.params[exposure])
    return {
        "n": int(model.nobs),
        "coefficient": coef,
        "irr": float(np.exp(coef)),
        "p_value": float(model.pvalues[exposure]),
        "ci_low": float(ci.iloc[0]),
        "ci_high": float(ci.iloc[1]),
        "covariates_used": covariates_used,
        "family": "Poisson(offset=log_populacao)",
        "cov_type": "HC3",
    }


def fit_negative_binomial(
    frame: pd.DataFrame,
    exposure: str,
    *,
    domain: str | DomainSpec = "dengue",
    alpha_dispersion: float = 1.0,
) -> dict | None:
    """Ajusta GLM Binomial Negativa com offset=log(populacao) e erros HC3 para superdispersao."""
    dom = resolve_domain(domain)
    if dom.numerator_col is None or dom.denominator_col is None:
        return None
    num_col = dom.numerator_col
    den_col = dom.denominator_col

    needed = {num_col, den_col, exposure}
    if needed.difference(frame.columns):
        return None

    work, raw_covariates, covariates_used = _select_covariates(
        frame, exposure, include_log_pop=False
    )
    work[exposure] = pd.to_numeric(work[exposure], errors="coerce")
    work[num_col] = pd.to_numeric(work[num_col], errors="coerce")
    work[den_col] = pd.to_numeric(work[den_col], errors="coerce")

    drop_cols = list(needed.union(raw_covariates))
    model_frame = work.dropna(subset=drop_cols).copy()
    model_frame = model_frame[(model_frame[den_col] > 0) & (model_frame[num_col] >= 0)].copy()

    design_cols = [exposure, *covariates_used]
    if len(model_frame) <= len(design_cols) + 2:
        return None

    x = sm.add_constant(model_frame[design_cols], has_constant="add")
    offset = np.log(model_frame[den_col].astype(float))
    try:
        model = sm.GLM(
            model_frame[num_col].astype(float),
            x,
            family=sm.families.NegativeBinomial(alpha=alpha_dispersion),
            offset=offset,
        ).fit(cov_type="HC3")
        ci = model.conf_int().loc[exposure]
        coef = float(model.params[exposure])
    except Exception:
        return None

    return {
        "n": int(model.nobs),
        "coefficient": coef,
        "irr": float(np.exp(coef)),
        "p_value": float(model.pvalues[exposure]),
        "ci_low": float(ci.iloc[0]),
        "ci_high": float(ci.iloc[1]),
        "covariates_used": covariates_used,
        "family": f"NegativeBinomial(alpha={alpha_dispersion}, offset=log_populacao)",
        "cov_type": "HC3",
    }


def fit_first_differences(
    frame: pd.DataFrame,
    exposure: str,
    *,
    outcome: str = "dengue_rate",
    period_col: str = "ano",
) -> dict | None:
    """Estima primeiras diferencas intra-municipio (delta y ~ delta x) em paineis multi-ano."""
    if period_col not in frame.columns or outcome not in frame.columns or exposure not in frame.columns:
        return None
    id_col = next((c for c in ("cod_ibge_6", "cod_ibge_7", "cod_ibge", "municipio") if c in frame.columns), None)
    if id_col is None:
        return None

    periods = sorted(int(p) for p in frame[period_col].dropna().unique())
    if len(periods) < 2:
        return None

    work = frame[[id_col, period_col, outcome, exposure]].dropna().copy()
    work = work.sort_values([id_col, period_col])
    work["dy"] = work.groupby(id_col)[outcome].diff()
    work["dx"] = work.groupby(id_col)[exposure].diff()
    diffs = work.dropna(subset=["dy", "dx"]).copy()

    if len(diffs) < 6 or diffs["dx"].nunique() < 2 or float(diffs["dx"].std()) < 1e-9:
        return None

    x = sm.add_constant(diffs[["dx"]], has_constant="add")
    try:
        model = sm.OLS(diffs["dy"], x).fit(cov_type="HC3")
        ci = model.conf_int().loc["dx"]
    except Exception:
        return None

    return {
        "n_diffs": int(model.nobs),
        "periods": periods,
        "coefficient": float(model.params["dx"]),
        "p_value": float(model.pvalues["dx"]),
        "ci_low": float(ci.iloc[0]),
        "ci_high": float(ci.iloc[1]),
        "r_squared": float(model.rsquared),
        "cov_type": "HC3",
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


def _evaluate_replication(
    replication_frame: pd.DataFrame,
    exposure: str,
    primary_sign: int,
    expected_direction: int | None,
    alpha: float,
    *,
    outcome_col: str,
    mode: str,
    descriptor: str,
    replication_sha256: str | None = None,
) -> dict:
    rep_model = fit_model(replication_frame, exposure, outcome=outcome_col)
    rep_hc3 = fit_model(replication_frame, exposure, outcome=outcome_col, cov_type="HC3")
    rep_sign = int(np.sign(rep_model["coefficient"]))
    dir_ok = (
        rep_sign == int(expected_direction)
        if expected_direction is not None
        else rep_sign == primary_sign and primary_sign != 0
    )
    replicated = bool(
        dir_ok
        and rep_sign == primary_sign
        and primary_sign != 0
        and rep_model["p_value"] < alpha
        and rep_hc3["p_value"] < alpha
    )
    return {
        "mode": mode,
        "descriptor": descriptor,
        "replication_data_sha256": replication_sha256,
        "replicated": replicated,
        "direction_matches": dir_ok,
        "model": rep_model,
        "hc3": rep_hc3,
    }


def run_investigation(
    data_path: str | Path,
    hypothesis_name: str,
    output_dir: str | Path,
    *,
    preregistration: dict | None = None,
    seed: int = 42,
    replication_data_path: str | Path | None = None,
    period_col: str = "ano",
    domain: str | DomainSpec | None = None,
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

    dom = resolve_domain(domain or spec.get("domain") or "dengue")
    outcome_col = dom.outcome_col

    np.random.seed(effective_seed)

    alpha = float(spec.get("alpha", 0.05))
    exposure = spec["exposure"]
    expected_direction = spec.get("expected_direction")

    suppressed_count = count_suppressed(data_path, domain=dom)
    full_frame = prepare_frame(data_path, domain=dom)

    # Split discovery vs holdout period when multiple periods exist and no external replication file is given
    period_filter: tuple[str, int] | None = None
    replication_holdout: pd.DataFrame | None = None
    discovery_period: int | None = None
    holdout_periods: list[int] = []

    if (
        replication_data_path is None
        and period_col in full_frame.columns
        and full_frame[period_col].dropna().nunique() >= 2
    ):
        periods = sorted(int(p) for p in full_frame[period_col].dropna().unique())
        discovery_period = periods[0]
        holdout_periods = periods[1:]
        frame = full_frame[full_frame[period_col] == discovery_period].copy()
        replication_holdout = full_frame[full_frame[period_col].isin(holdout_periods)].copy()
        period_filter = (period_col, discovery_period)
    else:
        frame = full_frame

    primary = fit_model(frame, exposure, outcome=outcome_col)

    threshold = frame[outcome_col].quantile(0.95)
    sensitivity_frame = frame[frame[outcome_col] < threshold]
    sensitivity = fit_model(sensitivity_frame, exposure, outcome=outcome_col)

    eb_col = f"{outcome_col}_eb"
    smoothed = (
        fit_model(frame, exposure, outcome=eb_col)
        if dom.numerator_col is not None and eb_col in frame.columns
        else None
    )
    count_model = (
        fit_count_model(frame, exposure, domain=dom)
        if dom.numerator_col is not None and dom.denominator_col is not None
        else None
    )
    negbin_model = fit_negative_binomial(frame, exposure, domain=dom)
    uf_fe_model = fit_uf_fixed_effects(frame, exposure, outcome=outcome_col)
    first_diffs = fit_first_differences(
        full_frame, exposure, outcome=outcome_col, period_col=period_col
    )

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
        period_filter=period_filter,
        domain=dom,
    )

    sign_primary = int(np.sign(primary["coefficient"]))
    sign_sensitivity = int(np.sign(sensitivity["coefficient"]))
    sign_smoothed = int(np.sign(smoothed["coefficient"])) if smoothed is not None else sign_primary
    sign_count = int(np.sign(count_model["coefficient"])) if count_model is not None else sign_primary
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
        and sign_primary == sign_count
        and sign_primary != 0
        and adversarial["confirmed"]
    )

    replication: dict | None = None
    if replication_data_path is not None:
        rep_frame = prepare_frame(replication_data_path, domain=dom)
        replication = _evaluate_replication(
            rep_frame,
            exposure,
            sign_primary,
            expected_direction,
            alpha,
            outcome_col=outcome_col,
            mode="second_dataset",
            descriptor=str(replication_data_path),
            replication_sha256=sha256(replication_data_path),
        )
    elif replication_holdout is not None and len(replication_holdout) >= 6:
        replication = _evaluate_replication(
            replication_holdout,
            exposure,
            sign_primary,
            expected_direction,
            alpha,
            outcome_col=outcome_col,
            mode="temporal_period",
            descriptor=f"descoberta={discovery_period}; replicacao={holdout_periods}",
            replication_sha256=sha256(data_path),
        )

    if robust and replication is not None and replication["replicated"]:
        evidence = "replicado"
    elif robust:
        evidence = "robusto"
    else:
        evidence = "exploratorio"

    result = {
        "hypothesis_id": hypothesis_name,
        "domain": dom.domain_id,
        "outcome_col": outcome_col,
        "analyzed_at": datetime.now(timezone.utc).isoformat(),
        "seed": effective_seed,
        "alpha": alpha,
        "discovery_period": discovery_period,
        "expected_direction": expected_direction,
        "direction_matches": direction_matches,
        "evidence": evidence,
        "primary": primary,
        "sensitivity": sensitivity,
        "smoothed": smoothed,
        "count_model": count_model,
        "negative_binomial": negbin_model,
        "uf_fixed_effects": uf_fe_model,
        "first_differences": first_diffs,
        "replication": replication,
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
    "fit_count_model",
    "fit_first_differences",
    "fit_model",
    "fit_negative_binomial",
    "fit_uf_fixed_effects",
    "prepare_frame",
    "run_investigation",
]
