import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dados_abertos_agent.analysis import fit_count_model, fit_model, prepare_frame, run_investigation
from dados_abertos_agent.cli import main as cli_main
from dados_abertos_agent.connectors import (
    IBGESidraConnector,
    INMETConnector,
    LicenseValidationError,
    OpenDataSUSConnector,
    SampleRequiredError,
    SourceMetadata,
    ibge6_to_ibge7,
    normalize_ibge_code,
    validate_license,
)
from dados_abertos_agent.memory import approve_hypothesis, record_result
from dados_abertos_agent.pipeline import build_municipal_panel
from dados_abertos_agent.preregistration import create_preregistration
from dados_abertos_agent.reporting import generate_reports
from dados_abertos_agent.catalog import write_catalog

MULTIYEAR_DATA = Path("data/sample/dengue_municipal_multiyear.csv")


def test_ibge_code_normalization_matches_official_check_digits():
    assert ibge6_to_ibge7("355030") == "3550308"  # Sao Paulo
    assert ibge6_to_ibge7("330455") == "3304557"  # Rio de Janeiro
    assert ibge6_to_ibge7("310620") == "3106200"  # Belo Horizonte
    assert normalize_ibge_code(3550308) == ("355030", "3550308")
    assert normalize_ibge_code("261160") == ("261160", "2611606")  # Recife
    with pytest.raises(ValueError):
        normalize_ibge_code("123")


def test_license_validation_blocks_unconfirmed_or_restricted():
    bad_license = SourceMetadata(
        source_id="bad",
        name="Fonte sem licenca",
        provider="X",
        license_name="A confirmar pela fonte original",
        attribution="Org X",
        url="https://example.org",
        domain="teste",
    )
    with pytest.raises(LicenseValidationError):
        validate_license(bad_license)

    bad_attr = SourceMetadata(
        source_id="bad2",
        name="Fonte sem atribuicao",
        provider="X",
        license_name="CC-BY-4.0",
        attribution="",
        url="https://example.org",
        domain="teste",
    )
    with pytest.raises(LicenseValidationError):
        validate_license(bad_attr)


def test_ibge_sidra_connector_enforces_sample_first_and_parses_payload(tmp_path):
    fake_payload = [
        {"D1C": "Municipio (Codigo)", "D1N": "Municipio", "D3C": "Ano", "V": "Valor"},
        {"D1C": "3550308", "D1N": "Sao Paulo - SP", "D3C": "2022", "V": "11451999"},
        {"D1C": "3304557", "D1N": "Rio de Janeiro - RJ", "D3C": "2022", "V": "6211223"},
        {"D1C": "3106200", "D1N": "Belo Horizonte - MG", "D3C": "2022", "V": "-"},
    ]
    connector = IBGESidraConnector(fetcher=lambda url: fake_payload)

    with pytest.raises(SampleRequiredError):
        connector.fetch_full(preset="populacao")

    preview = connector.fetch_sample(limit=2, preset="populacao", output_dir=tmp_path)
    assert preview.sample_rows == 2
    assert (tmp_path / "ibge_sidra_sample.json").exists()

    full = connector.fetch_full(preset="populacao")
    assert len(full) == 3
    assert full.loc[0, "cod_ibge_6"] == "355030"
    assert full.loc[0, "uf"] == "SP"
    assert full.loc[0, "populacao"] == 11451999.0
    assert pd.isna(full.loc[2, "populacao"])


def test_opendatasus_connector_aggregates_sinan_microdata_and_api(tmp_path):
    sinan_csv = tmp_path / "sinan_dengue.csv"
    pd.DataFrame(
        [
            {"ID_MUNICIP": "355030", "DT_NOTIFIC": "2022-03-10"},
            {"ID_MUNICIP": "355030", "DT_NOTIFIC": "2022-04-12"},
            {"ID_MUNICIP": "330455", "DT_NOTIFIC": "2022-05-01"},
            {"ID_MUNICIP": "355030", "DT_NOTIFIC": "2023-02-15"},
        ]
    ).to_csv(sinan_csv, index=False)

    connector = OpenDataSUSConnector()
    with pytest.raises(SampleRequiredError):
        connector.fetch_full(input_file=sinan_csv)

    preview = connector.fetch_sample(limit=2, input_file=sinan_csv, output_dir=tmp_path)
    assert preview.sample_rows >= 1

    agg = connector.fetch_full(input_file=sinan_csv)
    sp_2022 = agg[(agg["cod_ibge_7"] == "3550308") & (agg["ano"] == 2022)]
    assert int(sp_2022["dengue_casos"].iloc[0]) == 2
    assert len(agg) == 3

    # Test InfoDengue API CSV parsing
    api_csv = "SE,casos\n202201,15\n202202,25\n"
    api_conn = OpenDataSUSConnector(fetcher=lambda url: api_csv)
    api_conn.fetch_sample(limit=1, geocodes=["3550308"], year=2022)
    api_full = api_conn.fetch_full(geocodes=["3550308"], year=2022)
    assert int(api_full["dengue_casos"].iloc[0]) == 40
    assert api_full["cod_ibge_6"].iloc[0] == "355030"


def test_inmet_connector_parses_brazilian_csv_and_stations(tmp_path):
    inmet_csv = tmp_path / "INMET_SP_2022.CSV"
    inmet_csv.write_text(
        "\n".join(
            [
                "REGIAO:;SE",
                "UF:;SP",
                "ESTACAO:;SAO PAULO",
                "DATA;HORA;PRECIPITACAO TOTAL, HORARIO (mm);TEMPERATURA DO AR - BULBO SECO, HORARIA (C)",
                "2022-01-01;0000;10,5;22,0",
                "2022-01-02;0000;4,5;24,0",
                "2022-01-03;0000;-9999;-9999",
            ]
        ),
        encoding="utf-8",
    )

    connector = INMETConnector()
    preview = connector.fetch_sample(limit=2, input_file=inmet_csv, cod_ibge="3550308")
    assert preview.sample_rows == 1
    full = connector.fetch_full(input_file=inmet_csv, cod_ibge="3550308")
    assert full.loc[0, "cod_ibge_6"] == "355030"
    assert np.isclose(full.loc[0, "temperatura"], 23.0)
    assert np.isclose(full.loc[0, "precipitacao"], 15.0)

    # Stations API
    fake_stations = [
        {"CD_ESTACAO": "A701", "DC_NOME": "SAO PAULO", "SG_ESTADO": "SP", "CD_SITUACAO": "Operante", "VL_LATITUDE": "-23.5", "VL_LONGITUDE": "-46.6"},
        {"CD_ESTACAO": "A602", "DC_NOME": "RIO", "SG_ESTADO": "RJ", "CD_SITUACAO": "Operante", "VL_LATITUDE": "-22.9", "VL_LONGITUDE": "-43.2"},
    ]
    st_conn = INMETConnector(fetcher=lambda url: fake_stations)
    st_conn.fetch_sample(limit=1, uf="SP")
    st_full = st_conn.fetch_full(uf="SP")
    assert len(st_full) == 1
    assert st_full.loc[0, "station_code"] == "A701"


def test_duckdb_build_municipal_panel_joins_6_and_7_digit_codes(tmp_path):
    dengue = tmp_path / "dengue.csv"
    ibge = tmp_path / "ibge.csv"
    clima = tmp_path / "clima.csv"

    pd.DataFrame(
        [
            {"ID_MUNICIP": "355030", "ano": 2022, "dengue_casos": 100},
            {"ID_MUNICIP": "355030", "ano": 2023, "dengue_casos": 140},
            {"ID_MUNICIP": "330455", "ano": 2022, "dengue_casos": 200},
            {"ID_MUNICIP": "330455", "ano": 2023, "dengue_casos": 220},
        ]
    ).to_csv(dengue, index=False)

    # Static Censo 2022 IBGE table with 7-digit codes joined across 2022 & 2023
    pd.DataFrame(
        [
            {"cod_ibge_7": "3550308", "municipio": "Sao Paulo", "uf": "SP", "ano": 2022, "populacao": 11451999, "saneamento": 92.5, "renda": 4800},
            {"cod_ibge_7": "3304557", "municipio": "Rio de Janeiro", "uf": "RJ", "ano": 2022, "populacao": 6211223, "saneamento": 84.0, "renda": 4100},
        ]
    ).to_csv(ibge, index=False)

    # Climate table joined by (municipio, uf, ano) without IBGE code
    pd.DataFrame(
        [
            {"municipio": "SAO PAULO", "uf": "SP", "ano": 2022, "temperatura": 20.8, "precipitacao": 1420},
            {"municipio": "SAO PAULO", "uf": "SP", "ano": 2023, "temperatura": 21.2, "precipitacao": 1390},
            {"municipio": "RIO DE JANEIRO", "uf": "RJ", "ano": 2022, "temperatura": 24.5, "precipitacao": 1210},
            {"municipio": "RIO DE JANEIRO", "uf": "RJ", "ano": 2023, "temperatura": 24.9, "precipitacao": 1180},
        ]
    ).to_csv(clima, index=False)

    out_parquet = tmp_path / "derived" / "panel.parquet"
    cat_dir = tmp_path / "artifacts"
    summary = build_municipal_panel(dengue, ibge, clima, output_path=out_parquet, catalog_dir=cat_dir)

    assert out_parquet.exists()
    assert summary["rows"] == 4
    assert summary["municipalities"] == 2
    assert summary["years"] == [2022, 2023]
    assert summary["join_match_rate"] == 1.0

    catalog = json.loads((cat_dir / "catalog.json").read_text(encoding="utf-8"))
    assert "dictionary" in catalog
    assert catalog["coverage"]["years"] == [2022, 2023]
    panel_df = pd.read_parquet(out_parquet)
    assert set(panel_df["temperatura"].dropna()) == {20.8, 21.2, 24.5, 24.9}


def test_poisson_count_model_and_uf_clustered_se_and_cooks_d():
    frame = prepare_frame(MULTIYEAR_DATA)
    frame_2022 = frame[frame["ano"] == 2022].copy()

    ols = fit_model(frame_2022, "saneamento")
    assert "max_cooks_d" in ols
    assert "influential_count" in ols

    clustered = fit_model(frame_2022, "saneamento", cluster_col="uf")
    assert clustered["cov_type"] == "cluster:uf"
    assert clustered["n"] == 24

    pois = fit_count_model(frame_2022, "saneamento")
    assert pois["n"] == 24
    assert pois["coefficient"] < 0
    assert 0 < pois["irr"] < 1.0
    assert 0.0 <= pois["p_value"] <= 1.0

    # Without the 0.965-collinear renda covariate, Poisson GLM shows clear significance
    pois_unadjusted = fit_count_model(frame_2022.drop(columns=["renda"]), "saneamento")
    assert pois_unadjusted["coefficient"] < 0
    assert 0 < pois_unadjusted["irr"] < 1.0
    assert pois_unadjusted["p_value"] < 0.01


def test_multiyear_replication_promotes_evidence_to_replicado(tmp_path):
    prereg = create_preregistration("dengue_saneamento", MULTIYEAR_DATA, tmp_path)
    catalog = write_catalog(MULTIYEAR_DATA, tmp_path)
    result = run_investigation(MULTIYEAR_DATA, "dengue_saneamento", tmp_path, preregistration=prereg)

    assert result["small_numbers_suppressed"] == 2  # Bora (2022: 4, 2023: 6)
    assert result["discovery_period"] == 2022
    assert result["replication"] is not None
    assert result["replication"]["mode"] == "temporal_period"
    assert result["replication"]["replicated"] is True
    assert result["adversarial"]["confirmed"] is True
    assert result["adversarial"]["clustered_uf"] is not None
    assert result["evidence"] == "replicado"

    record_result(tmp_path, result, prereg)
    md_path, nb_path = generate_reports(MULTIYEAR_DATA, result, prereg, catalog, tmp_path)
    md_text = md_path.read_text(encoding="utf-8")
    assert "**Selo de evidencia:** `replicado`" in md_text
    assert "## Replicacao" in md_text
    assert "GLM Poisson" in md_text
    assert nb_path.exists()

    # Replicated + confirmed finding can be approved WITHOUT --allow-exploratory!
    approval = approve_hypothesis(tmp_path, "dengue_saneamento", reviewer="Paulo")
    assert approval["evidence"] == "replicado"


def test_cross_dataset_replication_via_cli(tmp_path):
    df = pd.read_csv(MULTIYEAR_DATA)
    y2022 = tmp_path / "dengue_2022.csv"
    y2023 = tmp_path / "dengue_2023.csv"
    df[df["ano"] == 2022].to_csv(y2022, index=False)
    df[df["ano"] == 2023].to_csv(y2023, index=False)

    out = str(tmp_path / "artifacts")
    code = cli_main(
        [
            "investigate",
            str(y2022),
            "--hypothesis",
            "dengue_saneamento",
            "--replication-data",
            str(y2023),
            "--output-dir",
            out,
        ]
    )
    assert code == 0

    result = json.loads((Path(out) / "dengue_saneamento-result.json").read_text(encoding="utf-8"))
    assert result["replication"]["mode"] == "second_dataset"
    assert result["replication"]["replicated"] is True
    assert result["evidence"] == "replicado"

    # Approval without --allow-exploratory succeeds for replicado
    assert cli_main(["approve", "dengue_saneamento", "--reviewer", "Paulo", "--output-dir", out]) == 0


def test_cli_fetch_and_build_panel_end_to_end(tmp_path):
    sinan = tmp_path / "sinan.csv"
    pd.DataFrame(
        [
            {"ID_MUNICIP": "355030", "DT_NOTIFIC": "2022-03-01"},
            {"ID_MUNICIP": "355030", "DT_NOTIFIC": "2022-03-02"},
        ]
    ).to_csv(sinan, index=False)

    raw_dir = str(tmp_path / "raw")
    # --full must fail before sample inspection
    assert cli_main(["fetch", "datasus", "--input-file", str(sinan), "--full", "--output-dir", raw_dir]) == 2
    # sample succeeds and creates receipt
    assert cli_main(["fetch", "datasus", "--input-file", str(sinan), "--output-dir", raw_dir]) == 0
    # --full now succeeds using the receipt
    assert cli_main(["fetch", "datasus", "--input-file", str(sinan), "--full", "--output-dir", raw_dir]) == 0

    ibge = tmp_path / "ibge.csv"
    pd.DataFrame(
        [{"cod_ibge_7": "3550308", "municipio": "Sao Paulo", "uf": "SP", "ano": 2022, "populacao": 11451999}]
    ).to_csv(ibge, index=False)

    panel_out = str(tmp_path / "derived" / "panel.parquet")
    cat_out = str(tmp_path / "artifacts")
    assert (
        cli_main(
            [
                "build-panel",
                "--dengue",
                str(Path(raw_dir) / "opendatasus_dengue.parquet"),
                "--ibge",
                str(ibge),
                "--output",
                panel_out,
                "--catalog-dir",
                cat_out,
            ]
        )
        == 0
    )
    assert Path(panel_out).exists()
    assert (Path(cat_out) / "catalog.json").exists()
