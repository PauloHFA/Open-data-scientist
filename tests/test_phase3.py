import json
from pathlib import Path

import pytest

from dados_abertos_agent.agent import (
    AutonomousResearcher,
    InvestigationQueue,
    generate_and_run_analysis,
    propose_hypotheses,
    run_llm_adversarial_review,
)
from dados_abertos_agent.analysis import run_investigation
from dados_abertos_agent.catalog import write_catalog
from dados_abertos_agent.cli import main as cli_main
from dados_abertos_agent.llm import (
    AnthropicProvider,
    BudgetExceededError,
    BudgetTracker,
    GeminiProvider,
    LLMProvider,
    LLMResponse,
    LocalHeuristicProvider,
    OpenAICompatibleProvider,
    estimate_cost_usd,
)
from dados_abertos_agent.preregistration import create_preregistration
from dados_abertos_agent.sandbox import (
    UnsafeCodeError,
    build_script_docker_command,
    validate_generated_code_ast,
)

MULTIYEAR_DATA = Path("data/sample/dengue_municipal_multiyear.csv")


class SequenceLLM(LLMProvider):
    """Provedor fake deterministico que retorna uma sequencia controlada de respostas."""

    provider_name = "mock"

    def __init__(self, responses: list[str], *, model: str = "mock-v1", cost_per_call: float = 0.05) -> None:
        super().__init__(model=model)
        self._responses = list(responses)
        self._cost = cost_per_call
        self.calls = 0

    def complete(self, system_prompt: str, user_prompt: str, *, json_mode: bool = False, temperature: float = 0.2) -> LLMResponse:
        idx = min(self.calls, len(self._responses) - 1)
        text = self._responses[idx]
        self.calls += 1
        return LLMResponse(
            text=text,
            provider=self.provider_name,
            model=self.model,
            input_tokens=200,
            output_tokens=100,
            cost_usd=self._cost,
            latency_ms=1.0,
        )


def test_llm_providers_parse_openai_anthropic_and_gemini_payloads():
    openai = OpenAICompatibleProvider(
        model="gpt-4.1-mini",
        api_key="test",
        poster=lambda url, h, p: {
            "choices": [{"message": {"content": '{"ok": true}'}}],
            "usage": {"prompt_tokens": 1000, "completion_tokens": 500},
        },
    )
    r1 = openai.complete("sys", "user", json_mode=True)
    assert r1.text == '{"ok": true}'
    assert r1.cost_usd == estimate_cost_usd("gpt-4.1-mini", 1000, 500)

    anthropic = AnthropicProvider(
        model="claude-3-5-sonnet-latest",
        api_key="test",
        poster=lambda url, h, p: {
            "content": [{"type": "text", "text": "critica"}],
            "usage": {"input_tokens": 500, "output_tokens": 200},
        },
    )
    r2 = anthropic.complete("sys", "user")
    assert r2.text == "critica"
    assert r2.input_tokens == 500

    gemini = GeminiProvider(
        model="gemini-2.5-flash",
        api_key="test",
        poster=lambda url, h, p: {
            "candidates": [{"content": {"parts": [{"text": "resposta"}]}}],
            "usageMetadata": {"promptTokenCount": 300, "candidatesTokenCount": 150},
        },
    )
    r3 = gemini.complete("sys", "user", json_mode=True)
    assert r3.text == "resposta"
    assert r3.output_tokens == 150


def test_budget_tracker_enforces_per_investigation_and_daily_caps(tmp_path):
    budget = BudgetTracker(tmp_path, daily_budget_usd=0.25, per_investigation_budget_usd=0.10)
    resp = LLMResponse("ok", "mock", "m1", 100, 50, cost_usd=0.06, latency_ms=1.0)

    budget.check_budget("h1")
    budget.record("h1", "s1", resp)
    budget.check_budget("h1")
    budget.record("h1", "s2", resp)  # h1 total = 0.12 >= 0.10

    with pytest.raises(BudgetExceededError, match="investigacao"):
        budget.check_budget("h1")

    # Another investigation can run until daily budget (0.25) is exceeded
    budget.check_budget("h2")
    budget.record("h2", "s1", resp)
    budget.record("h2", "s2", resp)
    budget.record("h3", "s1", resp)  # daily total = 0.30 >= 0.25

    with pytest.raises(BudgetExceededError, match="diario"):
        budget.check_budget("h4")

    summary = budget.summary()
    assert summary["calls"] == 5
    assert summary["investigations_tracked"] == 3
    assert summary["total_cost_usd"] == pytest.approx(0.30)


def test_hypothesis_generator_rejects_hallucinated_columns_and_duplicates(tmp_path):
    catalog = write_catalog(MULTIYEAR_DATA, tmp_path)
    budget = BudgetTracker(tmp_path)

    # First mark dengue_saneamento as already tested in memory
    create_preregistration("dengue_saneamento", MULTIYEAR_DATA, tmp_path)
    (tmp_path / "hypothesis_memory.json").write_text(
        json.dumps([{"hypothesis_id": "dengue_saneamento", "p_value_raw": 0.01}]),
        encoding="utf-8",
    )

    llm = SequenceLLM(
        [
            json.dumps(
                {
                    "hypotheses": [
                        # Duplicate exposure -> must be skipped
                        {
                            "hypothesis_id": "dengue_saneamento_dup",
                            "question": "Duplicada?",
                            "exposure": "saneamento",
                            "expected_direction": -1,
                        },
                        # Hallucinated column -> must be skipped
                        {
                            "hypothesis_id": "dengue_fantasma",
                            "question": "Coluna inventada?",
                            "exposure": "coluna_que_nao_existe",
                            "expected_direction": 1,
                        },
                        # Valid new exposure -> must be preregistered
                        {
                            "hypothesis_id": "dengue_precipitacao",
                            "question": "Maior precipitacao associa-se a maior taxa de dengue?",
                            "exposure": "precipitacao",
                            "expected_direction": 1,
                            "alpha": 0.05,
                        },
                    ]
                }
            )
        ]
    )

    proposed = propose_hypotheses(catalog, MULTIYEAR_DATA, tmp_path, llm=llm, budget=budget, count=3)
    assert len(proposed) == 1
    assert proposed[0]["hypothesis_id"] == "dengue_precipitacao"
    assert proposed[0]["exposure"] == "precipitacao"
    assert (tmp_path / "dengue_precipitacao.json").exists()


def test_ast_guardrail_and_script_docker_command(tmp_path):
    validate_generated_code_ast("import pandas as pd\nimport numpy as np\nx = 1 + 1\n")

    for bad_code in (
        "import socket\n",
        "from urllib import request\n",
        "import subprocess\n",
        "eval('1+1')\n",
        "import os\nos.system('echo hi')\n",
    ):
        with pytest.raises(UnsafeCodeError):
            validate_generated_code_ast(bad_code)

    script = tmp_path / "analysis.py"
    script.write_text("print('ok')\n", encoding="utf-8")
    cmd = build_script_docker_command(script, MULTIYEAR_DATA, tmp_path, output_filename="out.json")
    joined = " ".join(cmd)
    assert "--network none" in joined
    assert "--read-only" in joined
    assert "--cap-drop ALL" in joined
    assert "--entrypoint python" in joined
    assert ":/work/analysis_script.py:ro" in joined


def test_codegen_debug_loop_recovers_within_limit_and_stops_on_max_attempts(tmp_path):
    catalog = write_catalog(MULTIYEAR_DATA, tmp_path)
    prereg = create_preregistration("dengue_saneamento", MULTIYEAR_DATA, tmp_path)
    budget = BudgetTracker(tmp_path)

    valid_script = (
        "import json, os\n"
        "from pathlib import Path\n"
        "import pandas as pd\n"
        "df = pd.read_csv(os.environ['AGENT_DATA_PATH'])\n"
        "df = df[df['dengue_casos'] >= 10]\n"
        "Path(os.environ['AGENT_OUTPUT_JSON']).write_text(json.dumps({'n': len(df), 'ok': True}))\n"
    )
    # Attempt 1: runtime bug; Attempt 2: forbidden import blocked by AST; Attempt 3: fixed script
    llm = SequenceLLM(
        [
            json.dumps({"code": "raise ValueError('erro proposital na tentativa 1')"}),
            json.dumps({"code": "import socket\nprint('bloqueado')"}),
            json.dumps({"code": valid_script}),
        ]
    )
    summary = generate_and_run_analysis(
        prereg,
        catalog,
        MULTIYEAR_DATA,
        tmp_path,
        llm=llm,
        budget=budget,
        max_attempts=3,
        sandbox_mode="subprocess_restricted",
    )
    assert summary["succeeded"] is True
    assert summary["attempts_used"] == 3
    assert summary["attempts"][0]["status"] == "failed"
    assert summary["attempts"][1]["status"] == "blocked_ast"
    assert summary["attempts"][2]["status"] == "succeeded"
    assert summary["output"]["ok"] is True
    assert (tmp_path / "dengue_saneamento-execution-log.json").exists()

    # Verify strict retry cap stops at max_attempts=2 when code never succeeds
    failing_llm = SequenceLLM([json.dumps({"code": "raise RuntimeError('falha persistente')"})])
    failed = generate_and_run_analysis(
        prereg,
        catalog,
        MULTIYEAR_DATA,
        tmp_path,
        llm=failing_llm,
        budget=budget,
        max_attempts=2,
        sandbox_mode="subprocess_restricted",
    )
    assert failed["succeeded"] is False
    assert failed["attempts_used"] == 2
    assert failing_llm.calls == 2


def test_adversarial_llm_can_veto_but_never_upgrade(tmp_path):
    budget = BudgetTracker(tmp_path)
    prereg = create_preregistration("dengue_saneamento", MULTIYEAR_DATA, tmp_path)
    strong_res = run_investigation(MULTIYEAR_DATA, "dengue_saneamento", tmp_path, preregistration=prereg)
    assert strong_res["evidence"] == "replicado"

    # Case 1: Second model vetoes a replicado finding -> downgraded to exploratorio
    veto_llm = SequenceLLM(
        [
            json.dumps(
                {
                    "verdict": "reprovado",
                    "critiques": ["Variavel confundidora critica nao controlada"],
                    "omitted_variables": ["densidade_urbana"],
                    "reverse_causality_notes": "Possivel",
                    "ecological_fallacy_ok": True,
                    "recommended_evidence_cap": "exploratorio",
                }
            )
        ],
        model="second-model-v1",
    )
    review = run_llm_adversarial_review(
        prereg,
        strong_res,
        adversarial_llm=veto_llm,
        primary_model_id="openai:gpt-4.1-mini",
        budget=budget,
    )
    assert review["distinct_from_primary"] is True
    assert review["final_confirmed"] is False
    assert review["final_evidence"] == "exploratorio"

    # Case 2: Second model tries to upgrade a failed/exploratory finding -> blocked!
    prereg_weak = create_preregistration("dengue_clima", MULTIYEAR_DATA, tmp_path)
    weak_res = run_investigation(MULTIYEAR_DATA, "dengue_clima", tmp_path, preregistration=prereg_weak)
    assert weak_res["evidence"] == "exploratorio"
    assert weak_res["adversarial"]["confirmed"] is False

    rubber_stamp_llm = SequenceLLM(
        [
            json.dumps(
                {
                    "verdict": "confirmado",
                    "critiques": [],
                    "omitted_variables": [],
                    "reverse_causality_notes": "",
                    "ecological_fallacy_ok": True,
                    "recommended_evidence_cap": "replicado",
                }
            )
        ],
        model="same-model",
    )
    review_weak = run_llm_adversarial_review(
        prereg_weak,
        weak_res,
        adversarial_llm=rubber_stamp_llm,
        primary_model_id="mock:same-model",
        budget=budget,
    )
    assert review_weak["distinct_from_primary"] is False
    assert review_weak["final_confirmed"] is False
    assert review_weak["final_evidence"] == "exploratorio"
    assert any("mesmo modelo" in w for w in review_weak["warnings"])


def test_resumable_queue_pauses_on_budget_and_resumes_cleanly(tmp_path):
    primary = LocalHeuristicProvider(model="heuristic-primary-v1", role="primary")
    expensive_adv = SequenceLLM(
        [
            json.dumps(
                {
                    "verdict": "confirmado",
                    "critiques": [],
                    "omitted_variables": ["subnotificacao"],
                    "reverse_causality_notes": "Baixo risco no curto prazo",
                    "ecological_fallacy_ok": True,
                    "recommended_evidence_cap": "replicado",
                }
            )
        ],
        model="expensive-reviewer",
        cost_per_call=0.08,
    )

    researcher = AutonomousResearcher(
        tmp_path,
        primary_llm=primary,
        adversarial_llm=expensive_adv,
        daily_budget_usd=0.05,  # job 1 starts at $0.00 and spends $0.08; job 2 pauses at $0.08 >= $0.05
        per_investigation_budget_usd=0.50,
    )
    jobs = researcher.propose_and_enqueue(MULTIYEAR_DATA, count=2)
    assert len(jobs) == 2

    run1 = researcher.process_queue()
    assert run1["budget_paused"] is True
    assert run1["queue_stats"]["counts"]["completed"] == 1
    assert run1["queue_stats"]["counts"]["budget_paused"] == 1

    # Resume with increased daily budget -> finishes remaining job without redoing job 1
    researcher_resumed = AutonomousResearcher(
        tmp_path,
        primary_llm=primary,
        adversarial_llm=expensive_adv,
        daily_budget_usd=1.00,
        per_investigation_budget_usd=0.50,
    )
    run2 = researcher_resumed.process_queue(resume_paused=True)
    assert run2["budget_paused"] is False
    assert run2["queue_stats"]["counts"]["completed"] == 2
    assert run2["queue_stats"]["counts"]["budget_paused"] == 0
    assert (tmp_path / "negative-report.md").exists()


def test_cli_autonomous_propose_run_queue_and_status(tmp_path, capsys):
    out = str(tmp_path)
    assert cli_main(["propose", str(MULTIYEAR_DATA), "--count", "3", "--output-dir", out]) == 0
    assert (
        cli_main(
            [
                "run-queue",
                "--output-dir",
                out,
                "--with-codegen",
                "--sandbox-mode",
                "subprocess_restricted",
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert cli_main(["status", "--output-dir", out]) == 0
    status_payload = json.loads(capsys.readouterr().out)
    assert status_payload["queue"]["completed"] == 3
    assert status_payload["queue"]["total_jobs"] == 3
    assert 0.0 <= status_payload["queue"]["adversarial_approval_rate"] <= 1.0

    # Verify LLM review section was rendered into Markdown reports
    md_files = list(Path(out).glob("dengue_*.md"))
    assert len(md_files) == 3
    assert any("Segundo modelo adversario" in f.read_text(encoding="utf-8") for f in md_files)
