import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dados_abertos_agent.adversarial import adversarial_review
from dados_abertos_agent.analysis import (
    count_suppressed,
    empirical_bayes_rates,
    fit_model,
    prepare_frame,
    run_investigation,
)
from dados_abertos_agent.catalog import profile_csv, write_catalog
from dados_abertos_agent.cli import main as cli_main
from dados_abertos_agent.memory import approve_hypothesis, negative_report, record_result
from dados_abertos_agent.preregistration import create_preregistration, verify_preregistration
from dados_abertos_agent.reporting import generate_reports
from dados_abertos_agent.sandbox import build_docker_command

DATA = Path("data/sample/dengue_municipal.csv")


def test_catalog_profiles_csv():
    catalog = profile_csv(DATA)
    assert catalog["rows"] == 10
    assert catalog["columns"] == 7
    assert catalog["period"] == {"start": 2022, "end": 2022}
    assert len(catalog["data_sha256"]) == 64
    assert "profiled_at" in catalog
    assert "dengue_casos" in catalog["numeric_summary"]


def test_catalog_supports_parquet(tmp_path):
    parquet_path = tmp_path / "dengue.parquet"
    pd.read_csv(DATA).to_parquet(parquet_path, index=False)
    catalog = profile_csv(parquet_path)
    assert catalog["rows"] == 10
    assert catalog["columns"] == 7

    prereg = create_preregistration("dengue_saneamento", parquet_path, tmp_path)
    result = run_investigation(parquet_path, "dengue_saneamento", tmp_path, preregistration=prereg)
    _, nb_path = generate_reports(parquet_path, result, prereg, catalog, tmp_path)
    assert "pd.read_parquet(" in nb_path.read_text(encoding="utf-8")


def test_preregistration_precedes_result(tmp_path):
    preregistration = create_preregistration("dengue_saneamento", DATA, tmp_path)
    assert preregistration["exposure"] == "saneamento"
    assert preregistration["data_sha256"]
    assert preregistration["seed"] == 42
    assert preregistration["immutable"] is True
    assert preregistration["created_at"]
    assert (tmp_path / "dengue_saneamento.json").exists()


def test_preregistration_is_immutable(tmp_path):
    first = create_preregistration("dengue_saneamento", DATA, tmp_path, seed=42)
    second = create_preregistration("dengue_saneamento", DATA, tmp_path, seed=42)
    assert second["created_at"] == first["created_at"]

    with pytest.raises(FileExistsError):
        create_preregistration("dengue_saneamento", DATA, tmp_path, seed=99)

    overwritten = create_preregistration(
        "dengue_saneamento", DATA, tmp_path, seed=99, overwrite=True
    )
    assert overwritten["seed"] == 99


def test_preregistration_hash_mismatch_rejected(tmp_path):
    csv_copy = tmp_path / "sample.csv"
    csv_copy.write_text(DATA.read_text(encoding="utf-8"), encoding="utf-8")
    prereg = create_preregistration("dengue_saneamento", csv_copy, tmp_path)

    # Tamper with data after preregistration
    csv_copy.write_text(
        csv_copy.read_text(encoding="utf-8") + "Kilo,2022,90000,150,40.0,1600,30.0\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="SHA-256"):
        verify_preregistration(prereg, csv_copy)


def test_investigation_is_complete_and_persisted(tmp_path):
    result = run_investigation(DATA, "dengue_saneamento", tmp_path)
    assert result["evidence"] in {"exploratorio", "robusto", "replicado"}
    assert result["primary"]["n"] > 0
    assert "p_value_raw" in result
    assert "p_value_adjusted" in result
    assert "smoothed" in result
    assert result["adversarial"]["reproduced"] is True
    assert "hc3" in result["adversarial"]
    assert "loo" in result["adversarial"]
    assert "max_vif" in result["adversarial"]
    assert (tmp_path / "dengue_saneamento-result.json").exists()


def test_small_numbers_are_suppressed_end_to_end(tmp_path):
    df = pd.read_csv(DATA)
    extra = pd.DataFrame(
        [
            {
                "municipio": "PequenoA",
                "ano": 2022,
                "populacao": 5000,
                "dengue_casos": 3,
                "saneamento": 45.0,
                "renda": 1500,
                "temperatura": 29.5,
            },
            {
                "municipio": "PequenoB",
                "ano": 2022,
                "populacao": 8000,
                "dengue_casos": 9,
                "saneamento": 50.0,
                "renda": 1600,
                "temperatura": 28.9,
            },
        ]
    )
    csv_path = tmp_path / "with_small.csv"
    pd.concat([df, extra], ignore_index=True).to_csv(csv_path, index=False)

    assert count_suppressed(csv_path) == 2
    cleaned = prepare_frame(csv_path)
    assert len(cleaned) == 10
    assert (cleaned["dengue_casos"] >= 10).all()
    assert "PequenoA" not in set(cleaned["municipio"])
    assert "PequenoB" not in set(cleaned["municipio"])

    prereg = create_preregistration("dengue_saneamento", csv_path, tmp_path)
    catalog = write_catalog(csv_path, tmp_path)
    result = run_investigation(csv_path, "dengue_saneamento", tmp_path, preregistration=prereg)
    assert result["small_numbers_suppressed"] == 2
    assert result["primary"]["n"] == 10

    md_path, nb_path = generate_reports(csv_path, result, prereg, catalog, tmp_path)
    assert "Municipios suprimidos (`dengue_casos < 10`): 2" in md_path.read_text(encoding="utf-8")
    nb_text = nb_path.read_text(encoding="utf-8")
    assert "dengue_casos'] >= 10" in nb_text


def test_multiple_testing_bh_across_family(tmp_path):
    prereg1 = create_preregistration("dengue_saneamento", DATA, tmp_path)
    res1 = run_investigation(DATA, "dengue_saneamento", tmp_path, preregistration=prereg1)
    record_result(tmp_path, res1, prereg1)

    prereg2 = create_preregistration("dengue_clima", DATA, tmp_path)
    res2 = run_investigation(DATA, "dengue_clima", tmp_path, preregistration=prereg2)
    mem2 = record_result(tmp_path, res2, prereg2)

    assert res2["multiple_testing_family_size"] == 2
    assert mem2["multiple_testing_family_size"] == 2

    memory = json.loads((tmp_path / "hypothesis_memory.json").read_text(encoding="utf-8"))
    assert len(memory) == 2
    assert all(item["multiple_testing_family_size"] == 2 for item in memory)
    # The smaller raw p-value in a 2-test BH family must be strictly adjusted (or capped at 1)
    by_raw = sorted(memory, key=lambda x: x["p_value_raw"])
    expected_adj_small = min(1.0, by_raw[0]["p_value_raw"] * 2.0)
    assert np.isclose(by_raw[0]["p_value_adjusted"], min(expected_adj_small, by_raw[1]["p_value_raw"]))


def test_empirical_bayes_shrinks_small_populations_more():
    # Two municipalities with identical raw rate (200/100k) above the global rate (~100/100k)
    cases = pd.Series([20, 200, 100, 100, 100])
    pop = pd.Series([10_000, 100_000, 100_000, 100_000, 100_000])
    eb = empirical_bayes_rates(cases, pop)
    # Small population (index 0) must shrink closer to global rate than large population (index 1)
    assert eb.iloc[0] < eb.iloc[1] < 200.0


def test_conditional_covariates_without_renda(tmp_path):
    df = pd.read_csv(DATA).drop(columns=["renda"])
    csv_path = tmp_path / "no_renda.csv"
    df.to_csv(csv_path, index=False)

    frame = prepare_frame(csv_path)
    model = fit_model(frame, "saneamento")
    assert model["covariates_used"] == ["log_populacao"]
    assert model["n"] == 10


def test_adversarial_confirms_strong_signal_and_rejects_wrong_direction(tmp_path):
    rng = np.random.default_rng(123)
    n = 30
    pop = rng.integers(30_000, 250_000, size=n)
    saneamento = rng.uniform(30.0, 95.0, size=n)
    renda = rng.uniform(1500.0, 5000.0, size=n)  # independent from saneamento (low VIF)
    temperatura = rng.uniform(22.0, 31.0, size=n)
    rate = 250.0 - 2.0 * saneamento + 0.002 * renda + rng.normal(0, 5.0, size=n)
    casos = np.maximum(15, np.round(rate * pop / 100_000.0)).astype(int)

    csv_path = tmp_path / "strong.csv"
    pd.DataFrame(
        {
            "municipio": [f"M{i}" for i in range(n)],
            "ano": 2023,
            "populacao": pop,
            "dengue_casos": casos,
            "saneamento": saneamento,
            "renda": renda,
            "temperatura": temperatura,
        }
    ).to_csv(csv_path, index=False)

    prereg = create_preregistration("dengue_saneamento", csv_path, tmp_path)
    res = run_investigation(csv_path, "dengue_saneamento", tmp_path, preregistration=prereg)
    assert res["evidence"] == "robusto"
    assert res["adversarial"]["confirmed"] is True
    assert res["adversarial"]["reproduced"] is True
    assert res["adversarial"]["loo"]["sign_stable"] is True

    # Wrong expected direction must fail adversarial confirmation
    wrong_dir = adversarial_review(
        csv_path,
        "saneamento",
        res["primary"],
        expected_direction=1,
    )
    assert wrong_dir["confirmed"] is False
    assert wrong_dir["direction_matches"] is False


def test_approve_workflow_and_audit_trail(tmp_path):
    prereg = create_preregistration("dengue_saneamento", DATA, tmp_path)
    catalog = write_catalog(DATA, tmp_path)
    res = run_investigation(DATA, "dengue_saneamento", tmp_path, preregistration=prereg)
    record_result(tmp_path, res, prereg)
    generate_reports(DATA, res, prereg, catalog, tmp_path)

    # Exploratory result cannot be approved without explicit flag
    with pytest.raises(ValueError, match="allow-exploratory"):
        approve_hypothesis(tmp_path, "dengue_saneamento", reviewer="Ana")

    approval = approve_hypothesis(
        tmp_path,
        "dengue_saneamento",
        reviewer="Ana",
        notes="Aprovado como estudo exploratorio",
        allow_exploratory=True,
    )
    assert approval["reviewer"] == "Ana"
    assert len(approval["report_sha256"]) == 64
    assert len(approval["notebook_sha256"]) == 64

    approvals = json.loads((tmp_path / "approvals.json").read_text(encoding="utf-8"))
    assert len(approvals) == 1
    memory = json.loads((tmp_path / "hypothesis_memory.json").read_text(encoding="utf-8"))
    assert memory[0]["approved"] is True
    assert memory[0]["approved_by"] == "Ana"


def test_negative_report_keeps_failed_hypotheses(tmp_path):
    memory = tmp_path / "hypothesis_memory.json"
    memory.write_text(
        json.dumps(
            [
                {
                    "hypothesis_id": "a",
                    "question": "Hipotese A",
                    "confirmed": False,
                    "evidence": "exploratorio",
                    "p_value_raw": 0.2,
                    "p_value_adjusted": 0.2,
                    "multiple_testing_family_size": 1,
                }
            ]
        ),
        encoding="utf-8",
    )
    report = negative_report(tmp_path)
    text = report.read_text(encoding="utf-8")
    assert "Hipotese A" in text
    assert "Negativas/nao confirmadas: 1" in text


def test_sandbox_docker_command_is_hardened(tmp_path):
    cmd = build_docker_command(DATA, "dengue_saneamento", tmp_path, seed=7)
    joined = " ".join(cmd)
    assert "--network none" in joined
    assert "--read-only" in joined
    assert "--cap-drop ALL" in joined
    assert "--security-opt no-new-privileges" in joined
    assert "--tmpfs /tmp:rw,noexec,nosuid,size=64m" in joined
    assert "--pids-limit 128" in joined
    assert ":/data:ro" in joined
    assert ":/output:rw" in joined
    assert "--output-dir /output" in joined
    assert "--seed 7" in joined


def test_cli_end_to_end(tmp_path):
    out = str(tmp_path)
    assert cli_main(["catalog", str(DATA), "--output-dir", out]) == 0
    assert (
        cli_main(
            ["investigate", str(DATA), "--hypothesis", "dengue_saneamento", "--output-dir", out]
        )
        == 0
    )
    assert (
        cli_main(["investigate", str(DATA), "--hypothesis", "dengue_clima", "--output-dir", out])
        == 0
    )
    assert cli_main(["negatives", "--output-dir", out]) == 0
    # Exploratory approval denied without --allow-exploratory
    assert (
        cli_main(["approve", "dengue_saneamento", "--reviewer", "Paulo", "--output-dir", out]) == 2
    )
    # Exploratory approval succeeds with --allow-exploratory
    assert (
        cli_main(
            [
                "approve",
                "dengue_saneamento",
                "--reviewer",
                "Paulo",
                "--allow-exploratory",
                "--output-dir",
                out,
            ]
        )
        == 0
    )
