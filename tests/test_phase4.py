import json
from pathlib import Path

import nbformat as nbf

from dados_abertos_agent.analysis import run_investigation
from dados_abertos_agent.catalog import write_catalog
from dados_abertos_agent.cli import main as cli_main
from dados_abertos_agent.memory import approve_hypothesis, record_result
from dados_abertos_agent.notebook_runner import execute_notebook
from dados_abertos_agent.pilot import generate_pilot_dataset, run_pilot
from dados_abertos_agent.preregistration import create_preregistration
from dados_abertos_agent.publisher import publish_site
from dados_abertos_agent.reporting import generate_reports

SAMPLE_DATA = Path("data/sample/dengue_municipal.csv")


def test_notebook_runner_executes_valid_and_catches_broken_notebook(tmp_path):
    catalog = write_catalog(SAMPLE_DATA, tmp_path)
    prereg = create_preregistration("dengue_saneamento", SAMPLE_DATA, tmp_path)
    result = run_investigation(SAMPLE_DATA, "dengue_saneamento", tmp_path, preregistration=prereg)
    record_result(tmp_path, result, prereg)
    _, nb_path = generate_reports(SAMPLE_DATA, result, prereg, catalog, tmp_path)

    check = execute_notebook(nb_path)
    assert check["reproduced"] is True
    assert check["cells_executed"] == 2
    assert check["error"] is None

    executed_nb = nbf.read(nb_path, as_version=4)
    code_cells = [c for c in executed_nb.cells if c.cell_type == "code"]
    assert code_cells[0]["execution_count"] == 1
    assert code_cells[1]["execution_count"] == 2

    # Broken notebook must fail reproducibility check cleanly
    broken = nbf.v4.new_notebook(cells=[nbf.v4.new_code_cell("x = 1 / 0")])
    broken_path = tmp_path / "broken.ipynb"
    nbf.write(broken, broken_path)
    broken_check = execute_notebook(broken_path)
    assert broken_check["reproduced"] is False
    assert "ZeroDivisionError" in (broken_check["error"] or "")


def test_pilot_runs_20_hypotheses_with_bh_and_reproduction_metrics(tmp_path):
    pilot_csv = generate_pilot_dataset(tmp_path / "pilot_panel.csv")
    out_dir = tmp_path / "pilot_artifacts"

    summary = run_pilot(
        pilot_csv,
        out_dir,
        count=20,
        execute_notebooks=True,
    )

    assert summary["hypotheses_tested"] == 20
    assert summary["evidence_breakdown"]["replicado"] >= 1
    assert summary["negative_hypotheses_count"] >= 10
    assert 0.0 < summary["adversarial_approval_rate"] < 1.0
    assert summary["notebooks_verified"] == 20
    assert summary["notebook_reproduction_rate"] == 1.0
    assert summary["approved_for_publication_count"] == 0
    assert (out_dir / "pilot-summary.json").exists()
    assert (out_dir / "pilot-summary.md").exists()

    memory = json.loads((out_dir / "hypothesis_memory.json").read_text(encoding="utf-8"))
    assert len(memory) == 20
    assert all(m["multiple_testing_family_size"] == 20 for m in memory)


def test_publisher_enforces_human_approval_and_detects_tampering(tmp_path):
    pilot_csv = generate_pilot_dataset(tmp_path / "pilot_panel.csv")
    out_dir = tmp_path / "artifacts"
    site_dir = tmp_path / "site"

    run_pilot(pilot_csv, out_dir, count=3, execute_notebooks=True)
    memory = json.loads((out_dir / "hypothesis_memory.json").read_text(encoding="utf-8"))
    assert len(memory) == 3

    # Before any human approval -> ZERO reports published even if replicado!
    pub0 = publish_site(out_dir, site_dir)
    assert pub0["published_ids"] == []
    assert len(pub0["skipped_unapproved"]) == 3
    assert (site_dir / "index.html").exists()
    assert (site_dir / "negatives.html").exists()
    assert (site_dir / "metrics.json").exists()

    # Approve 2 hypotheses (handling whether each is strong or exploratory)
    approved_targets = memory[:2]
    for item in approved_targets:
        is_strong = item["evidence"] in {"robusto", "replicado"} and item["confirmed"]
        approve_hypothesis(
            out_dir,
            item["hypothesis_id"],
            reviewer="Paulo",
            notes="Revisado no piloto",
            allow_exploratory=not is_strong,
        )

    pub1 = publish_site(out_dir, site_dir)
    expected_ids = [item["hypothesis_id"] for item in approved_targets]
    assert set(pub1["published_ids"]) == set(expected_ids)
    assert len(pub1["skipped_unapproved"]) == 1
    assert pub1["blocked_tampered"] == []

    for hid in expected_ids:
        assert (site_dir / "reports" / f"{hid}.html").exists()
        assert (site_dir / "assets" / f"{hid}.ipynb").exists()
        assert (site_dir / "assets" / f"{hid}.md").exists()

    index_html = (site_dir / "index.html").read_text(encoding="utf-8")
    assert expected_ids[0] in index_html
    assert "falacia ecologica" in index_html

    # Tamper with the first approved report AFTER human approval -> must be blocked!
    tampered_id = expected_ids[0]
    md_file = out_dir / f"{tampered_id}.md"
    md_file.write_text(md_file.read_text(encoding="utf-8") + "\nAlteracao nao autorizada!\n", encoding="utf-8")

    pub2 = publish_site(out_dir, site_dir)
    assert tampered_id not in pub2["published_ids"]
    assert expected_ids[1] in pub2["published_ids"]
    assert any(b["hypothesis_id"] == tampered_id for b in pub2["blocked_tampered"])


def test_cli_pilot_verify_notebook_approve_and_publish(tmp_path):
    pilot_csv = generate_pilot_dataset(tmp_path / "pilot_panel.csv")
    out_dir = str(tmp_path / "artifacts")
    site_dir = str(tmp_path / "site")

    assert cli_main(["pilot", str(pilot_csv), "--count", "3", "--output-dir", out_dir]) == 0
    memory = json.loads((Path(out_dir) / "hypothesis_memory.json").read_text(encoding="utf-8"))
    first_id = memory[0]["hypothesis_id"]

    assert cli_main(["verify-notebook", str(Path(out_dir) / f"{first_id}.ipynb")]) == 0

    approve_args = ["approve", first_id, "--reviewer", "Paulo", "--output-dir", out_dir]
    if memory[0]["evidence"] not in {"robusto", "replicado"} or not memory[0]["confirmed"]:
        approve_args.append("--allow-exploratory")
    assert cli_main(approve_args) == 0

    assert cli_main(["publish", "--output-dir", out_dir, "--site-dir", site_dir]) == 0
    metrics = json.loads((Path(site_dir) / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["published_reports_count"] == 1
    assert metrics["notebook_reproduction_rate"] == 1.0
