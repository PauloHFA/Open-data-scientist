from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nbformat as nbf
from jinja2 import Template

from dados_abertos_agent.analysis import prepare_frame
from dados_abertos_agent.domains import resolve_domain

REPORT_TEMPLATE = Template(
    """# Relatorio: {{ preregistration.question }}

**Selo de evidencia:** `{{ result.evidence }}` · **Dominio:** `{{ domain.domain_id }}`

## O que foi testado

- Hipotese pre-registrada: {{ preregistration.question }}
- Exposicao: `{{ exposure }}`
- Desfecho: `{{ domain.outcome_col }}` ({{ domain.outcome_label }})
- Metodo: {{ preregistration.method }}
- Covariaveis utilizadas: `{{ covariates_text }}`
- Direcao esperada: `{{ expected_direction_text }}` (compativel: `{{ direction_matches_text }}`)
- Correcao multipla: Benjamini-Hochberg (`m = {{ family_size }}` hipotese(s) na familia)
- Seed aleatoria: `{{ seed }}`
- Pre-registrado em (UTC): `{{ created_at }}`

## Resultado primario

- N (apos supressao de pequenos numeros): {{ primary.n }}
{% if domain.numerator_col %}- Municipios suprimidos (`{{ domain.numerator_col }} < {{ domain.min_count }}`): {{ result.small_numbers_suppressed }}
{% endif %}- Coeficiente: {{ "%.4f"|format(primary.coefficient) }}
- IC 95%: [{{ "%.4f"|format(primary.ci_low) }}, {{ "%.4f"|format(primary.ci_high) }}]
- p-valor bruto: {{ "%.4g"|format(p_value_raw) }}
- p-valor corrigido (BH): {{ "%.4g"|format(result.p_value_adjusted) }}
- R-quadrado: {{ "%.4f"|format(primary.r_squared) }}

## Sensibilidade, suavizacao e especificacoes alternativas

- Sem percentil 95: N={{ sensitivity.n }}, coeficiente={{ "%.4f"|format(sensitivity.coefficient) }}, p-valor={{ "%.4g"|format(sensitivity.p_value) }}
{% if smoothed %}- Taxa suavizada (Empirical Bayes): N={{ smoothed.n }}, coeficiente={{ "%.4f"|format(smoothed.coefficient) }}, p-valor={{ "%.4g"|format(smoothed.p_value) }}
{% endif %}{% if count_model %}- Modelo de contagem (GLM Poisson com offset populacional, HC3): N={{ count_model.n }}, coeficiente={{ "%.4f"|format(count_model.coefficient) }}, IRR={{ "%.4f"|format(count_model.irr) }}, p-valor={{ "%.4g"|format(count_model.p_value) }}
{% endif %}{% if negative_binomial %}- Modelo de superdispersao (GLM Binomial Negativa, HC3): N={{ negative_binomial.n }}, coeficiente={{ "%.4f"|format(negative_binomial.coefficient) }}, IRR={{ "%.4f"|format(negative_binomial.irr) }}, p-valor={{ "%.4g"|format(negative_binomial.p_value) }}
{% endif %}{% if uf_fixed_effects %}- Efeitos fixos de UF (`C(uf)`, HC3): N={{ uf_fixed_effects.n }} ({{ uf_fixed_effects.n_ufs }} UFs), coeficiente={{ "%.4f"|format(uf_fixed_effects.coefficient) }}, p-valor={{ "%.4g"|format(uf_fixed_effects.p_value) }}
{% endif %}{% if first_differences %}- Primeiras diferencas intra-municipio (painel {{ first_differences.periods }}): N={{ first_differences.n_diffs }}, coeficiente={{ "%.4f"|format(first_differences.coefficient) }}, p-valor={{ "%.4g"|format(first_differences.p_value) }}
{% endif %}{% if primary.max_cooks_d is defined %}- Diagnostico de influencia (Cook's D): maximo={{ "%.3f"|format(primary.max_cooks_d) }}, observacoes acima de 4/n={{ primary.influential_count }}
{% endif %}
{% if replication %}## Replicacao

- Modo: `{{ replication.mode }}` (`{{ replication.descriptor }}`)
- Replicado: `{{ "true" if replication.replicated else "false" }}`
- N={{ replication.model.n }}, coeficiente={{ "%.4f"|format(replication.model.coefficient) }}, p-valor={{ "%.4g"|format(replication.model.p_value) }}, p-valor HC3={{ "%.4g"|format(replication.hc3.p_value) }}
- Ressalva: mesmo o selo `replicado` confirma estabilidade estatistica em outro periodo/base, nao causalidade ou conclusao clinica.

{% endif %}## Revisor adversario

- Confirmado: `{{ "true" if adversarial.confirmed else "false" }}`
- Reproducao independente: `{{ reproduced_text }}`
{% if adversarial.hc3 %}- Erros-padrao robustos (HC3): coeficiente={{ "%.4f"|format(adversarial.hc3.coefficient) }}, p-valor={{ "%.4g"|format(adversarial.hc3.p_value) }}
{% endif %}{% if adversarial.clustered_uf %}- Erros-padrao clusterizados por UF: coeficiente={{ "%.4f"|format(adversarial.clustered_uf.coefficient) }}, p-valor={{ "%.4g"|format(adversarial.clustered_uf.p_value) }}
{% endif %}{% if adversarial.loo %}- Estabilidade leave-one-out: sinal estavel=`{{ "true" if adversarial.loo.sign_stable else "false" }}` ({{ adversarial.loo.runs }} execucoes)
{% endif %}{% if adversarial.max_vif is not none %}- Diagnostico de colinearidade (VIF maximo): {{ "%.2f"|format(adversarial.max_vif) }}
{% endif %}{% if adversarial.codegen_reconciliation %}- Conciliacao codigo gerado vs. nucleo deterministico: `{{ "alinhado" if adversarial.codegen_reconciliation.matched else "divergente" }}` ({{ adversarial.codegen_reconciliation.reason }})
{% endif %}- Metodo: {{ adversarial.method }}
- Justificativa: {{ adversarial.reason }}
{% if adversarial.warnings %}- Ressalvas: {{ adversarial.warnings | join("; ") }}
{% endif %}{% if adversarial.llm_review %}- Segundo modelo adversario: `{{ adversarial.llm_review.reviewer_model }}` (distinto do primario: `{{ "true" if adversarial.llm_review.distinct_from_primary else "false" }}`) — veredito: `{{ adversarial.llm_review.verdict }}`
{% if adversarial.llm_review.critiques %}- Criticas do revisor LLM: {{ adversarial.llm_review.critiques | join("; ") }}
{% endif %}{% if adversarial.llm_review.omitted_variables %}- Variaveis omitidas sinalizadas: {{ adversarial.llm_review.omitted_variables | join(", ") }}
{% endif %}{% if adversarial.llm_review.reverse_causality_notes %}- Causalidade reversa: {{ adversarial.llm_review.reverse_causality_notes }}
{% endif %}{% endif %}
## Catalogo e reproducibilidade

- Arquivo: `{{ catalog.source }}`
- SHA-256: `{{ preregistration.data_sha256 }}`
- Periodo: `{{ period_text }}`
- Licenca: `{{ catalog.license }}`
- Comando: `dados-agent investigate {{ data_path }} --hypothesis {{ result.hypothesis_id }} --seed {{ seed }}`

## Limitacoes obrigatorias

- Correlacao nao demonstra causalidade.
- Dados agregados por municipio nao permitem inferencia sobre individuos (falacia ecologica).
- O resultado nao e conclusao clinica nem recomendacao de saude publica.
{% if domain.numerator_col %}- Contagens pequenas (< {{ domain.min_count }} casos) sao suprimidas nos modelos, graficos e notebooks para reduzir risco de reidentificacao.
{% endif %}- Esta amostra nao substitui dados licenciados ou atualizados das fontes originais.

## Aprovacao

Publicacao requer aprovacao humana explicita (`dados-agent approve {{ result.hypothesis_id }} --reviewer "<nome>"`). Este artefato nao foi publicado automaticamente.
"""
)


def _generate_forest_plot(result: dict[str, Any], output_path: Path) -> Path | None:
    specs: list[tuple[str, dict[str, Any]]] = [
        ("Primario (OLS)", result["primary"]),
    ]
    adv = result.get("adversarial") or {}
    if isinstance(adv.get("hc3"), dict):
        specs.append(("Robusto (HC3)", adv["hc3"]))
    if isinstance(result.get("sensitivity"), dict):
        specs.append(("Sensibilidade (< p95)", result["sensitivity"]))
    if isinstance(result.get("smoothed"), dict):
        specs.append(("Empirical Bayes", result["smoothed"]))
    if isinstance(result.get("uf_fixed_effects"), dict):
        specs.append(("Efeitos Fixos UF", result["uf_fixed_effects"]))
    rep = result.get("replication")
    if isinstance(rep, dict) and isinstance(rep.get("model"), dict):
        specs.append(("Replicacao", rep["model"]))

    valid = [
        (label, m)
        for label, m in specs
        if all(
            m.get(k) is not None and isinstance(m.get(k), (int, float))
            for k in ("coefficient", "ci_low", "ci_high")
        )
    ]
    if len(valid) < 2:
        return None

    labels = [item[0] for item in valid][::-1]
    coefs = [float(item[1]["coefficient"]) for item in valid][::-1]
    lows = [float(item[1]["ci_low"]) for item in valid][::-1]
    highs = [float(item[1]["ci_high"]) for item in valid][::-1]
    err_low = [max(0.0, c - lo) for c, lo in zip(coefs, lows)]
    err_high = [max(0.0, hi - c) for c, hi in zip(coefs, highs)]

    fig, ax = plt.subplots(figsize=(7.2, max(3.2, 0.55 * len(valid) + 1.2)))
    y_pos = list(range(len(valid)))
    ax.axvline(0.0, color="#888888", linestyle="--", linewidth=1.0)
    ax.errorbar(
        coefs,
        y_pos,
        xerr=[err_low, err_high],
        fmt="o",
        color="#1d4ed8",
        ecolor="#64748b",
        capsize=4,
        linewidth=1.5,
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Coeficiente estimado (IC 95%)")
    ax.set_title(f"Comparacao de robustez — {result['hypothesis_id']}")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def generate_reports(
    data_path: str | Path,
    result: dict,
    preregistration: dict,
    catalog: dict,
    output_dir: str | Path,
) -> tuple[Path, Path]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    dom = resolve_domain(result.get("domain") or preregistration.get("domain") or "dengue")
    outcome_col = dom.outcome_col
    eb_col = f"{outcome_col}_eb"

    # Privacy guard: always filter small counts via prepare_frame before plotting
    frame = prepare_frame(data_path, domain=dom)
    exposure = preregistration["exposure"]

    plot_path = output / f"{result['hypothesis_id']}.png"
    if exposure in frame and outcome_col in frame and not frame.empty:
        fig, ax = plt.subplots(figsize=(7, 4))
        label_main = (
            f"Taxa bruta (suprimidos < {dom.min_count})"
            if dom.numerator_col
            else dom.outcome_label
        )
        ax.scatter(frame[exposure], frame[outcome_col], label=label_main)
        if eb_col in frame:
            ax.scatter(
                frame[exposure],
                frame[eb_col],
                alpha=0.7,
                marker="^",
                label="Taxa suavizada (Empirical Bayes)",
            )
            ax.legend(fontsize=8)
        ax.set_xlabel(exposure)
        ax.set_ylabel(dom.outcome_label)
        ax.grid(alpha=0.2)
        fig.tight_layout()
        fig.savefig(plot_path, dpi=150)
        plt.close(fig)

    forest_path = output / f"{result['hypothesis_id']}_forest.png"
    _generate_forest_plot(result, forest_path)

    primary = result["primary"]
    sensitivity = result["sensitivity"]
    smoothed = result.get("smoothed")
    count_model = result.get("count_model")
    negative_binomial = result.get("negative_binomial")
    uf_fixed_effects = result.get("uf_fixed_effects")
    first_differences = result.get("first_differences")
    replication = result.get("replication")
    adversarial = result["adversarial"]
    period = catalog.get("period")
    period_text = (
        f"{period['start']} a {period['end']}"
        if isinstance(period, dict)
        else "Nao informado"
    )
    covariates = primary.get("covariates_used", ["renda", "log_populacao"])
    covariates_text = ", ".join(covariates) if covariates else "nenhuma"

    exp_dir = result.get("expected_direction", preregistration.get("expected_direction"))
    expected_direction_text = (
        "negativa (-1)" if exp_dir == -1 else "positiva (+1)" if exp_dir == 1 else "nao especificada"
    )
    direction_matches = result.get("direction_matches")
    direction_matches_text = (
        "sim" if direction_matches is True else "nao" if direction_matches is False else "n/a"
    )
    reproduced = adversarial.get("reproduced")
    reproduced_text = "true" if reproduced is True else "false" if reproduced is False else "n/a"

    markdown = REPORT_TEMPLATE.render(
        domain=dom,
        preregistration=preregistration,
        result=result,
        exposure=exposure,
        primary=primary,
        sensitivity=sensitivity,
        smoothed=smoothed,
        count_model=count_model,
        negative_binomial=negative_binomial,
        uf_fixed_effects=uf_fixed_effects,
        first_differences=first_differences,
        replication=replication,
        adversarial=adversarial,
        catalog=catalog,
        period_text=period_text,
        covariates_text=covariates_text,
        expected_direction_text=expected_direction_text,
        direction_matches_text=direction_matches_text,
        reproduced_text=reproduced_text,
        family_size=result.get("multiple_testing_family_size", 1),
        p_value_raw=result.get("p_value_raw", primary["p_value"]),
        seed=result.get("seed", preregistration.get("seed", 42)),
        created_at=preregistration.get("created_at", "Nao informado"),
        data_path=data_path,
    )

    markdown_path = output / f"{result['hypothesis_id']}.md"
    markdown_path.write_text(markdown, encoding="utf-8")

    notebook = nbf.v4.new_notebook()
    notebook["metadata"]["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    reader_call = (
        f"pd.read_parquet(r'{data_path}')"
        if Path(data_path).suffix.lower() == ".parquet"
        else f"pd.read_csv(r'{data_path}')"
    )
    if dom.numerator_col and dom.denominator_col:
        prep_code = (
            "import pandas as pd\n"
            f"raw = {reader_call}\n"
            f"frame = raw[(raw['{dom.denominator_col}'] > 0) & (raw['{dom.numerator_col}'] >= {dom.min_count})].copy()\n"
            f"frame['{outcome_col}'] = frame['{dom.numerator_col}'] * {dom.rate_scale} / frame['{dom.denominator_col}']\n"
            "frame.head()"
        )
    else:
        prep_code = (
            "import pandas as pd\n"
            f"raw = {reader_call}\n"
            f"frame = raw[raw['{outcome_col}'].notna()].copy()\n"
            "frame.head()"
        )

    notebook.cells = [
        nbf.v4.new_markdown_cell(markdown),
        nbf.v4.new_markdown_cell(
            "## Dados utilizados (com regras de privacidade do dominio)"
        ),
        nbf.v4.new_code_cell(prep_code),
        nbf.v4.new_markdown_cell(
            "O grafico abaixo representa a associacao ecologica observada, nao uma relacao causal."
        ),
        nbf.v4.new_code_cell(
            "import matplotlib.pyplot as plt\n"
            f"frame.plot.scatter(x='{exposure}', y='{outcome_col}')\n"
            f"plt.ylabel('{dom.outcome_label}')\n"
            "plt.show()"
        ),
    ]
    notebook_path = output / f"{result['hypothesis_id']}.ipynb"
    nbf.write(notebook, notebook_path)
    return markdown_path, notebook_path
