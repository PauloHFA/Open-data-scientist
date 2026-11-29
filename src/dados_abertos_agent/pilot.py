from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from dados_abertos_agent.agent.orchestrator import AutonomousResearcher
from dados_abertos_agent.llm.providers import LLMProvider, build_provider
from dados_abertos_agent.notebook_runner import execute_notebook

PILOT_INDICATORS: list[tuple[str, int]] = [
    ("saneamento", -1),
    ("coleta_lixo", -1),
    ("agua_encanada", -1),
    ("temperatura", 1),
    ("precipitacao", 1),
    ("umidade", 1),
    ("cobertura_esf", -1),
    ("leitos_por_10k", -1),
    ("urbanizacao", 1),
    ("densidade_demografica", 1),
    ("escolaridade", -1),
    ("desemprego", 1),
    ("area_verde", -1),
    ("idade_mediana", -1),
    ("mobilidade", 1),
    ("gasto_saude_pc", -1),
    ("vulnerabilidade_social", 1),
    ("alagamentos", 1),
    ("pib_per_capita", -1),
    ("acesso_internet", -1),
]


def generate_pilot_dataset(
    output_path: str | Path = "data/sample/dengue_pilot_panel.csv",
    *,
    seed: int = 2026,
    n_municipalities: int = 36,
) -> Path:
    """Gera painel municipal multi-ano (2022-2023) com 20 indicadores para rodada piloto reproduzivel."""
    rng = np.random.default_rng(seed)
    ufs = ["SP", "RJ", "MG", "BA", "PE", "PR", "CE", "GO", "RS"]
    base_ibge = [
        "3550308", "3509502", "3543402", "3549805",
        "3304557", "3303302", "3301702", "3303500",
        "3106200", "3170206", "3118601", "3143302",
        "2927408", "2910800", "2933307", "2914802",
        "2611606", "2607901", "2604106", "2611101",
        "4106902", "4113700", "4115200", "4108304",
        "2304400", "2307304", "2312908", "2303709",
        "5208707", "5201405", "5201108", "5218805",
        "4314902", "4305108", "4314407", "4316907",
    ]
    n = min(n_municipalities, len(base_ibge))

    pop = rng.integers(45_000, 850_000, size=n)
    renda = rng.uniform(1800.0, 5200.0, size=n)

    # 5 indicators with genuine multi-year ecological signal independent of renda
    saneamento = rng.uniform(35.0, 95.0, size=n)
    coleta_lixo = rng.uniform(50.0, 99.0, size=n)
    cobertura_esf = rng.uniform(30.0, 95.0, size=n)
    alagamentos = rng.uniform(0.0, 25.0, size=n)
    vulnerabilidade_social = rng.uniform(0.15, 0.75, size=n)

    # 15 indicators with weak or null association (realistic false-positive stress test for BH m=20)
    noise_vars = {
        "agua_encanada": rng.uniform(55.0, 99.0, size=n),
        "temperatura": rng.uniform(19.0, 29.0, size=n),
        "precipitacao": rng.uniform(600.0, 2200.0, size=n),
        "umidade": rng.uniform(50.0, 85.0, size=n),
        "leitos_por_10k": rng.uniform(8.0, 38.0, size=n),
        "urbanizacao": rng.uniform(60.0, 99.0, size=n),
        "densidade_demografica": rng.uniform(40.0, 3500.0, size=n),
        "escolaridade": rng.uniform(6.0, 12.0, size=n),
        "desemprego": rng.uniform(4.0, 16.0, size=n),
        "area_verde": rng.uniform(5.0, 45.0, size=n),
        "idade_mediana": rng.uniform(26.0, 40.0, size=n),
        "mobilidade": rng.uniform(15.0, 75.0, size=n),
        "gasto_saude_pc": rng.uniform(450.0, 1800.0, size=n),
        "pib_per_capita": rng.uniform(18_000.0, 75_000.0, size=n),
        "acesso_internet": rng.uniform(45.0, 95.0, size=n),
    }

    rows: list[dict[str, Any]] = []
    for year, year_shift in ((2022, 0.0), (2023, 25.0)):
        rate = (
            340.0
            + year_shift
            - 2.4 * saneamento
            - 1.6 * coleta_lixo
            - 1.3 * cobertura_esf
            + 5.5 * alagamentos
            + 180.0 * vulnerabilidade_social
            + 0.004 * renda
            + rng.normal(0.0, 14.0, size=n)
        )
        rate = np.maximum(25.0, rate)
        casos = np.maximum(15, np.round(rate * pop / 100_000.0)).astype(int)

        for i in range(n):
            row: dict[str, Any] = {
                "cod_ibge": base_ibge[i],
                "municipio": f"Municipio_{i + 1:02d}",
                "uf": ufs[i // 4 % len(ufs)],
                "ano": year,
                "populacao": int(pop[i]),
                "dengue_casos": int(casos[i]),
                "renda": round(float(renda[i]), 2),
                "saneamento": round(float(saneamento[i]), 2),
                "coleta_lixo": round(float(coleta_lixo[i]), 2),
                "cobertura_esf": round(float(cobertura_esf[i]), 2),
                "alagamentos": round(float(alagamentos[i]), 2),
                "vulnerabilidade_social": round(float(vulnerabilidade_social[i]), 4),
            }
            for col, vals in noise_vars.items():
                jitter = float(rng.normal(0.0, 0.3)) if year == 2023 else 0.0
                row[col] = round(float(vals[i]) + jitter, 2)
            rows.append(row)

        # Add 1 small-count municipality per year (< 10 cases) to verify privacy suppression
        small_row = dict(rows[-1])
        small_row["cod_ibge"] = "3507605"
        small_row["municipio"] = "Bora"
        small_row["uf"] = "SP"
        small_row["populacao"] = 907
        small_row["dengue_casos"] = 4 if year == 2022 else 6
        rows.append(small_row)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    return out


def run_pilot(
    data_path: str | Path,
    output_dir: str | Path = "artifacts/pilot",
    *,
    count: int = 20,
    primary_llm: LLMProvider | None = None,
    adversarial_llm: LLMProvider | None = None,
    daily_budget_usd: float = 10.0,
    per_investigation_budget_usd: float = 1.0,
    execute_notebooks: bool = True,
    with_codegen: bool = False,
    sandbox_mode: str = "docker",
    seed: int = 42,
    working_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Executa rodada piloto de N hipoteses (padrao 20), mede reproducao, custo e taxa adversaria."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    researcher = AutonomousResearcher(
        out,
        primary_llm=primary_llm or build_provider("heuristic", role="primary"),
        adversarial_llm=adversarial_llm or build_provider("heuristic", role="adversarial"),
        daily_budget_usd=daily_budget_usd,
        per_investigation_budget_usd=per_investigation_budget_usd,
    )

    jobs = researcher.propose_and_enqueue(data_path, count=count, seed=seed)
    run_summary = researcher.process_queue(
        with_codegen=with_codegen,
        sandbox_mode=sandbox_mode,
    )

    memory_path = out / "hypothesis_memory.json"
    memory = json.loads(memory_path.read_text(encoding="utf-8")) if memory_path.exists() else []

    notebook_checks: list[dict[str, Any]] = []
    if execute_notebooks:
        for entry in memory:
            nb_path = out / f"{entry['hypothesis_id']}.ipynb"
            if nb_path.exists():
                check = execute_notebook(nb_path, working_dir=working_dir)
                notebook_checks.append(check)

    reproduced_nbs = sum(1 for c in notebook_checks if c["reproduced"])
    reproduction_rate = (
        round(reproduced_nbs / len(notebook_checks), 4) if notebook_checks else None
    )

    replicado = [m for m in memory if m.get("evidence") == "replicado"]
    robusto = [m for m in memory if m.get("evidence") == "robusto"]
    exploratorio = [m for m in memory if m.get("evidence") == "exploratorio"]
    negatives = [
        m for m in memory if not m.get("confirmed") or m.get("evidence") not in {"robusto", "replicado"}
    ]
    approved = [m for m in memory if m.get("approved")]

    q_stats = run_summary["queue_stats"]
    b_stats = run_summary["budget_summary"]

    pilot_summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "data_path": str(data_path),
        "requested_hypotheses": int(count),
        "enqueued_now": len(jobs),
        "hypotheses_tested": len(memory),
        "evidence_breakdown": {
            "replicado": len(replicado),
            "robusto": len(robusto),
            "exploratorio": len(exploratorio),
        },
        "negative_hypotheses_count": len(negatives),
        "adversarial_approval_rate": q_stats["adversarial_approval_rate"],
        "notebooks_verified": len(notebook_checks),
        "notebooks_reproduced": reproduced_nbs,
        "notebook_reproduction_rate": reproduction_rate,
        "total_cost_usd": b_stats["total_cost_usd"],
        "avg_cost_per_report_usd": b_stats["avg_cost_per_investigation_usd"],
        "approved_for_publication_count": len(approved),
        "budget_paused": run_summary["budget_paused"],
        "notebook_checks": notebook_checks,
    }

    (out / "pilot-summary.json").write_text(
        json.dumps(pilot_summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    repro_text = (
        f"{reproduction_rate:.1%} ({reproduced_nbs}/{len(notebook_checks)})"
        if reproduction_rate is not None
        else "nao executada"
    )
    md_lines = [
        "# Resumo da Rodada Piloto",
        "",
        f"- Data (UTC): `{pilot_summary['generated_at']}`",
        f"- Base analisada: `{data_path}`",
        f"- Hipoteses testadas: **{pilot_summary['hypotheses_tested']}** (familia BH `m={pilot_summary['hypotheses_tested']}`)",
        f"- Selos de evidencia: `replicado={len(replicado)}`, `robusto={len(robusto)}`, `exploratorio={len(exploratorio)}`",
        f"- Hipoteses negativas/refutadas registradas: **{len(negatives)}**",
        f"- Taxa de aprovacao adversaria: **{q_stats['adversarial_approval_rate']:.1%}**",
        f"- Taxa de reproducao dos notebooks: **{repro_text}**",
        f"- Custo total / medio por relatorio: **${b_stats['total_cost_usd']:.4f}** / **${b_stats['avg_cost_per_investigation_usd']:.4f}**",
        f"- Aprovados por humano para publicacao: **{len(approved)}**",
        "",
        "## Proximo passo obrigatorio",
        "",
        "Revise manualmente os relatorios candidatos e aprove com `dados-agent approve <hypothesis_id> --reviewer \"<nome>\"` antes de publicar o site estatico com `dados-agent publish`.",
        "",
    ]
    (out / "pilot-summary.md").write_text("\n".join(md_lines), encoding="utf-8")
    return pilot_summary
