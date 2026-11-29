import json
from pathlib import Path

import numpy as np
import pandas as pd

from dados_abertos_agent.agent import AutonomousResearcher
from dados_abertos_agent.analysis import (
    fit_first_differences,
    fit_negative_binomial,
    fit_uf_fixed_effects,
    prepare_frame,
    run_investigation,
)
from dados_abertos_agent.catalog import write_catalog
from dados_abertos_agent.cli import main as cli_main
from dados_abertos_agent.domains import DOMAINS, resolve_domain
from dados_abertos_agent.llm import LLMProvider, LLMResponse
from dados_abertos_agent.memory import approve_hypothesis, record_result
from dados_abertos_agent.preregistration import create_custom_preregistration, create_preregistration
from dados_abertos_agent.publisher import markdown_to_html, publish_site
from dados_abertos_agent.reporting import generate_reports

MULTIYEAR_DATA = Path("data/sample/dengue_municipal_multiyear.csv")


def test_markdown_to_html_renders_semantics_and_escapes_xss():
    md = "# Titulo <script>alert(1)</script>\n\n## Secao\n\n- Item **forte** com `codigo`\n\nParagrafo simples."
    rendered = markdown_to_html(md)
    assert "<script>" not in rendered
    assert "&lt;script&gt;" in rendered
    assert "<h1>Titulo" in rendered
    assert "<h2>Secao</h2>" in rendered
    assert "<ul>" in rendered
    assert "<li>Item <strong>forte</strong> com <code>codigo</code></li>" in rendered
    assert "<p>Paragrafo simples.</p>" in rendered


def test_uf_fixed_effects_negative_binomial_and_first_differences(tmp_path):
    frame = prepare_frame(MULTIYEAR_DATA)
    frame_2022 = frame[frame["ano"] == 2022].copy()

    uf_fe = fit_uf_fixed_effects(frame_2022, "saneamento")
    assert uf_fe is not None
    assert uf_fe["n_ufs"] == 6
    assert "C(uf)" in uf_fe["covariates_used"]
    assert uf_fe["coefficient"] < 0

    negbin = fit_negative_binomial(frame_2022, "saneamento")
    assert negbin is not None
    assert negbin["n"] == 24
    assert negbin["coefficient"] < 0
    assert 0 < negbin["irr"] < 1.0

    # First-differences works on time-varying exposure (temperatura varies between 2022 and 2023)
    fd = fit_first_differences(frame, "temperatura")
    assert fd is not None
    assert fd["n_diffs"] == 24
    assert fd["periods"] == [2022, 2023]


def test_multi_domain_ideb_continuous_outcome_end_to_end(tmp_path):
    assert set(DOMAINS.keys()) >= {"dengue", "csap_internacoes", "ideb_educacao", "trabalho_formal"}
    assert resolve_domain("ideb_educacao").numerator_col is None

    rng = np.random.default_rng(77)
    n = 30
    gasto = rng.uniform(2500.0, 7500.0, size=n)
    renda = rng.uniform(1500.0, 5000.0, size=n)
    pop = rng.integers(20_000, 300_000, size=n)
    ufs = ["SP", "RJ", "MG", "BA", "PR"]
    rows = []
    for year in (2021, 2023):
        ideb = 3.2 + 0.0004 * gasto + 0.0001 * renda + rng.normal(0.0, 0.12, size=n)
        for i in range(n):
            rows.append(
                {
                    "cod_ibge": f"35{10000 + i}",
                    "municipio": f"Cidade_{i}",
                    "uf": ufs[i % len(ufs)],
                    "ano": year,
                    "populacao": int(pop[i]),
                    "renda": float(renda[i]),
                    "gasto_educacao_pc": float(gasto[i]),
                    "ideb": round(float(ideb[i]), 2),
                }
            )
    ideb_csv = tmp_path / "ideb_panel.csv"
    pd.DataFrame(rows).to_csv(ideb_csv, index=False)

    prereg = create_custom_preregistration(
        {
            "hypothesis_id": "ideb_gasto",
            "domain": "ideb_educacao",
            "question": "Maior gasto em educacao per capita associa-se a maior IDEB municipal?",
            "exposure": "gasto_educacao_pc",
            "outcome": "ideb",
            "expected_direction": 1,
        },
        ideb_csv,
        tmp_path,
    )
    catalog = write_catalog(ideb_csv, tmp_path)
    result = run_investigation(ideb_csv, "ideb_gasto", tmp_path, preregistration=prereg)
    assert result["domain"] == "ideb_educacao"
    assert result["evidence"] == "replicado"
    assert result["small_numbers_suppressed"] == 0
    assert result["uf_fixed_effects"] is not None

    md_path, nb_path = generate_reports(ideb_csv, result, prereg, catalog, tmp_path)
    assert (tmp_path / "ideb_gasto_forest.png").exists()
    assert "Efeitos fixos de UF" in md_path.read_text(encoding="utf-8")
    assert "ideb" in nb_path.read_text(encoding="utf-8")


def test_forest_plot_and_semantic_html_in_published_site(tmp_path):
    prereg = create_preregistration("dengue_saneamento", MULTIYEAR_DATA, tmp_path)
    catalog = write_catalog(MULTIYEAR_DATA, tmp_path)
    result = run_investigation(MULTIYEAR_DATA, "dengue_saneamento", tmp_path, preregistration=prereg)
    record_result(tmp_path, result, prereg)
    generate_reports(MULTIYEAR_DATA, result, prereg, catalog, tmp_path)

    assert (tmp_path / "dengue_saneamento_forest.png").exists()
    approve_hypothesis(tmp_path, "dengue_saneamento", reviewer="Paulo")

    site_dir = tmp_path / "site"
    publish_site(tmp_path, site_dir)
    assert (site_dir / "assets" / "dengue_saneamento_forest.png").exists()
    report_html = (site_dir / "reports" / "dengue_saneamento.html").read_text(encoding="utf-8")
    assert '<article class="report-body">' in report_html
    assert "<h2>Resultado primario</h2>" in report_html
    assert "dengue_saneamento_forest.png" in report_html


def test_codegen_reconciliation_flags_divergent_agent_script(tmp_path):
    class DivergentCodeLLM(LLMProvider):
        provider_name = "mock"

        def complete(self, system_prompt, user_prompt, *, json_mode=False, temperature=0.2):
            if "propor hipoteses" in system_prompt.lower():
                text = json.dumps(
                    {
                        "hypotheses": [
                            {
                                "hypothesis_id": "dengue_saneamento",
                                "question": "Menor saneamento aumenta taxa de dengue?",
                                "exposure": "saneamento",
                                "expected_direction": -1,
                            }
                        ]
                    }
                )
            else:
                # Script produces a wildly opposite positive coefficient (+999.0)
                script = (
                    "import json, os\nfrom pathlib import Path\n"
                    "Path(os.environ['AGENT_OUTPUT_JSON']).write_text("
                    "json.dumps({'coefficient': 999.0, 'n': 10}))\n"
                )
                text = json.dumps({"code": script})
            return LLMResponse(text, "mock", "mock-divergent", 100, 50, 0.0, 1.0)

    researcher = AutonomousResearcher(
        tmp_path,
        primary_llm=DivergentCodeLLM(model="mock-divergent"),
    )
    researcher.propose_and_enqueue(MULTIYEAR_DATA, count=1)
    researcher.process_queue(with_codegen=True, sandbox_mode="subprocess_restricted")

    result = json.loads((tmp_path / "dengue_saneamento-result.json").read_text(encoding="utf-8"))
    reconcil = result["adversarial"]["codegen_reconciliation"]
    assert reconcil["matched"] is False
    assert reconcil["sign_match"] is False
    assert any("Conciliacao codegen" in w for w in result["adversarial"]["warnings"])


def test_cli_review_non_interactive_and_interactive(tmp_path, monkeypatch, capsys):
    out = str(tmp_path)
    assert (
        cli_main(["investigate", str(MULTIYEAR_DATA), "--hypothesis", "dengue_saneamento", "--output-dir", out])
        == 0
    )
    capsys.readouterr()

    # Non-interactive lists pending report
    assert cli_main(["review", "--output-dir", out, "--non-interactive"]) == 0
    listed = capsys.readouterr().out
    assert "dengue_saneamento" in listed

    # Interactive approves report
    answers = iter(["a", "Aprovado na revisao guiada"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
    assert cli_main(["review", "--output-dir", out, "--reviewer", "Paulo"]) == 0

    memory = json.loads((tmp_path / "hypothesis_memory.json").read_text(encoding="utf-8"))
    assert memory[0]["approved"] is True
    assert memory[0]["approved_by"] == "Paulo"
