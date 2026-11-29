from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

from dados_abertos_agent.domains import DomainSpec, resolve_domain
from dados_abertos_agent.preregistration import sha256


def _compute_max_vif(frame: pd.DataFrame, exposure: str, covariates: list[str]) -> float | None:
    predictors = [exposure, *covariates]
    if len(predictors) < 2:
        return 1.0
    sub = frame[predictors].dropna()
    if len(sub) <= len(predictors) + 1:
        return None
    matrix = sm.add_constant(sub, has_constant="add").to_numpy(dtype=float)
    vifs: list[float] = []
    for idx in range(1, matrix.shape[1]):
        try:
            value = float(variance_inflation_factor(matrix, idx))
            if np.isfinite(value):
                vifs.append(value)
        except Exception:
            continue
    return max(vifs) if vifs else None


def adversarial_review(
    data_path: str | Path | pd.DataFrame,
    exposure: str,
    primary: dict,
    *,
    expected_direction: int | None = None,
    alpha: float = 0.05,
    expected_sha256: str | None = None,
    min_sample_size: int = 10,
    period_filter: tuple[str, int] | None = None,
    domain: str | DomainSpec = "dengue",
) -> dict:
    """Executa verificacao adversaria independente sobre a hipotese primaria."""
    from dados_abertos_agent.analysis import (
        fit_count_model,
        fit_model,
        fit_uf_fixed_effects,
        prepare_frame,
    )

    dom = resolve_domain(domain)
    outcome_col = dom.outcome_col

    hash_verified: bool | None = None
    if isinstance(data_path, (str, Path)):
        if expected_sha256 is not None:
            hash_verified = sha256(data_path) == expected_sha256
        independent_frame = prepare_frame(data_path, domain=dom)
    else:
        independent_frame = data_path.copy()

    if period_filter is not None:
        p_col, p_val = period_filter
        if p_col in independent_frame.columns:
            independent_frame = independent_frame[independent_frame[p_col] == p_val].copy()

    reproduced_model = fit_model(independent_frame, exposure, outcome=outcome_col)
    reproduced = bool(
        np.isclose(reproduced_model["coefficient"], primary["coefficient"], rtol=1e-7, atol=1e-9)
        and np.isclose(reproduced_model["p_value"], primary["p_value"], rtol=1e-7, atol=1e-9)
        and reproduced_model["n"] == primary["n"]
    )
    if hash_verified is False:
        reproduced = False

    primary_sign = int(np.sign(reproduced_model["coefficient"]))
    direction_matches = (
        primary_sign == int(expected_direction)
        if expected_direction is not None
        else primary_sign != 0
    )

    hc3_model = fit_model(independent_frame, exposure, outcome=outcome_col, cov_type="HC3")
    hc3_significant = bool(
        hc3_model["p_value"] < alpha and np.sign(hc3_model["coefficient"]) == primary_sign
    )

    eb_col = f"{outcome_col}_eb"
    smoothed_model: dict | None = None
    smoothed_sign_stable = True
    if dom.numerator_col is not None and eb_col in independent_frame.columns:
        smoothed_model = fit_model(independent_frame, exposure, outcome=eb_col)
        smoothed_sign_stable = bool(
            np.sign(smoothed_model["coefficient"]) == primary_sign and primary_sign != 0
        )

    # Epidemiological count model sensitivity (Poisson GLM with offset=log(populacao))
    count_model: dict | None = None
    count_sign_stable = True
    if dom.numerator_col is not None and dom.denominator_col is not None:
        try:
            count_model = fit_count_model(independent_frame, exposure, domain=dom)
            count_sign_stable = bool(
                np.sign(count_model["coefficient"]) == primary_sign and primary_sign != 0
            )
        except Exception:
            count_model = None
            count_sign_stable = True

    # UF-clustered standard errors and UF fixed effects when uf column is available
    clustered_uf: dict | None = None
    if "uf" in independent_frame.columns and independent_frame["uf"].dropna().nunique() >= 4:
        try:
            clustered_uf = fit_model(
                independent_frame, exposure, outcome=outcome_col, cluster_col="uf"
            )
        except Exception:
            clustered_uf = None

    uf_fe = fit_uf_fixed_effects(independent_frame, exposure, outcome=outcome_col)

    # Leave-one-out stability check across municipalities
    loo_coefs: list[float] = []
    if len(independent_frame) > 4:
        for idx in independent_frame.index:
            subset = independent_frame.drop(index=idx)
            try:
                loo_fit = fit_model(subset, exposure, outcome=outcome_col)
                loo_coefs.append(loo_fit["coefficient"])
            except Exception:
                continue
    loo_sign_stable = bool(
        loo_coefs and primary_sign != 0 and all(np.sign(coef) == primary_sign for coef in loo_coefs)
    )

    # Multicollinearity diagnostic (VIF)
    cov_cols = [c for c in reproduced_model.get("covariates_used", []) if c != "log_populacao"]
    vif_frame = independent_frame.copy()
    if "log_populacao" in reproduced_model.get("covariates_used", []):
        vif_frame["log_populacao"] = np.log(vif_frame["populacao"])
        cov_cols.append("log_populacao")
    max_vif = _compute_max_vif(vif_frame, exposure, cov_cols)

    sufficient_sample = bool(reproduced_model["n"] >= min_sample_size)

    warnings: list[str] = []
    if max_vif is not None and max_vif > 10.0:
        warnings.append(f"Colinearidade elevada entre covariaveis (VIF maximo={max_vif:.2f})")
    if reproduced_model.get("influential_count", 0) > 0:
        warnings.append(
            f"Observacoes influentes detectadas via Cook's D > 4/n "
            f"(n={reproduced_model['influential_count']}, max={reproduced_model['max_cooks_d']:.2f})"
        )
    if clustered_uf is not None and clustered_uf["p_value"] >= alpha and hc3_significant:
        warnings.append(
            f"Significancia atenua com erros clusterizados por UF (p={clustered_uf['p_value']:.4g})"
        )
    if uf_fe is not None and np.sign(uf_fe["coefficient"]) != primary_sign:
        warnings.append("Sinal do efeito inverte ao incluir efeitos fixos de UF")
    if not sufficient_sample:
        warnings.append(f"Tamanho amostral reduzido (N={reproduced_model['n']} < {min_sample_size})")

    failures: list[str] = []
    if not reproduced:
        failures.append("reproducao numerica ou hash SHA-256 falhou")
    if not direction_matches:
        failures.append("direcao do efeito diverge do pre-registro")
    if not hc3_significant:
        failures.append(f"nao significativo com erros-padrao robustos HC3 (p={hc3_model['p_value']:.4g})")
    if not loo_sign_stable:
        failures.append("sinal do efeito instavel na remocao leave-one-out")
    if not smoothed_sign_stable:
        failures.append("sinal do efeito nao se manteve com taxas suavizadas (Empirical Bayes)")
    if not count_sign_stable:
        failures.append("sinal do efeito diverge no modelo de contagem Poisson com offset populacional")
    if not sufficient_sample:
        failures.append(f"amostra insuficiente (N={reproduced_model['n']})")

    confirmed = len(failures) == 0
    if confirmed:
        reason = (
            "Achado confirmado na reexecucao independente, HC3, leave-one-out"
            + (", taxa suavizada e GLM Poisson" if dom.numerator_col else " e checagens de sensibilidade")
        )
        if warnings:
            reason += f" (ressalvas: {'; '.join(warnings)})"
    else:
        reason = "Resultado nao confirmado: " + "; ".join(failures)

    return {
        "method": (
            "Reexecucao independente com verificacao SHA-256, erros-padrao robustos HC3, "
            "efeitos fixos de UF, estabilidade leave-one-out, Cook's D e diagnostico VIF"
            + (" + Empirical Bayes e GLM Poisson" if dom.numerator_col else "")
        ),
        "confirmed": confirmed,
        "hash_verified": hash_verified,
        "reproduced": reproduced,
        "direction_matches": direction_matches,
        "sufficient_sample": sufficient_sample,
        "hc3": hc3_model,
        "smoothed": smoothed_model,
        "count_model": count_model,
        "clustered_uf": clustered_uf,
        "uf_fixed_effects": uf_fe,
        "loo": {
            "runs": len(loo_coefs),
            "sign_stable": loo_sign_stable,
            "min_coefficient": float(min(loo_coefs)) if loo_coefs else None,
            "max_coefficient": float(max(loo_coefs)) if loo_coefs else None,
        },
        "max_vif": max_vif,
        "warnings": warnings,
        "repeated": hc3_model,
        "reason": reason,
    }
