from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Callable

import duckdb
import pandas as pd

from dados_abertos_agent.connectors.base import (
    BaseConnector,
    SourceMetadata,
    http_get_text,
    normalize_ibge_code,
)


def build_infodengue_url(geocode: str, year: int, disease: str = "dengue") -> str:
    _, cod7 = normalize_ibge_code(geocode)
    return (
        "https://info.dengue.mat.br/api/alertcity"
        f"?geocode={cod7}&disease={disease}&format=csv"
        f"&ew_start=1&ew_end=53&ey_start={int(year)}&ey_end={int(year)}"
    )


def _read_local_limited(path: str | Path, limit: int | None = None) -> pd.DataFrame:
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"Arquivo OpenDATASUS nao encontrado: {source}")
    con = duckdb.connect(":memory:")
    try:
        limit_sql = f" LIMIT {int(limit)}" if limit is not None else ""
        if source.suffix.lower() == ".parquet":
            return con.execute(f"SELECT * FROM read_parquet(?){limit_sql}", [str(source)]).df()
        return con.execute(
            f"SELECT * FROM read_csv_auto(?, header=true){limit_sql}", [str(source)]
        ).df()
    finally:
        con.close()


def aggregate_sinan_dengue(frame: pd.DataFrame) -> pd.DataFrame:
    """Agrega microdados ou series semanais do SINAN/OpenDATASUS para (cod_ibge_6, cod_ibge_7, ano, dengue_casos)."""
    if frame.empty:
        return pd.DataFrame(columns=["cod_ibge_6", "cod_ibge_7", "ano", "dengue_casos"])

    cols_lower = {c.lower(): c for c in frame.columns}
    code_col = next(
        (
            cols_lower[k]
            for k in ("cod_ibge", "cod_ibge_7", "cod_ibge_6", "id_municip", "co_municip", "geocode", "municipio_codigo")
            if k in cols_lower
        ),
        None,
    )
    if code_col is None:
        raise ValueError(
            "Coluna de codigo municipal IBGE ausente nos dados DATASUS "
            "(esperado ID_MUNICIP, CO_MUNICIP, cod_ibge ou geocode)."
        )

    work = frame.copy()
    norm_codes = work[code_col].apply(lambda v: normalize_ibge_code(v) if pd.notna(v) else (None, None))
    work["cod_ibge_6"] = [pair[0] for pair in norm_codes]
    work["cod_ibge_7"] = [pair[1] for pair in norm_codes]
    work = work.dropna(subset=["cod_ibge_6"]).copy()

    if "ano" in cols_lower:
        work["ano"] = pd.to_numeric(work[cols_lower["ano"]], errors="coerce")
    elif "nu_ano" in cols_lower:
        work["ano"] = pd.to_numeric(work[cols_lower["nu_ano"]], errors="coerce")
    elif "dt_notific" in cols_lower:
        work["ano"] = pd.to_datetime(work[cols_lower["dt_notific"]], errors="coerce").dt.year
    elif "data_iniSE".lower() in cols_lower:
        work["ano"] = pd.to_datetime(work[cols_lower["data_inise"]], errors="coerce").dt.year
    elif "se" in cols_lower:
        work["ano"] = pd.to_numeric(work[cols_lower["se"]].astype(str).str[:4], errors="coerce")
    else:
        raise ValueError("Coluna de ano/data ausente nos dados DATASUS (ano, NU_ANO, DT_NOTIFIC ou SE).")

    work = work.dropna(subset=["ano"]).copy()
    work["ano"] = work["ano"].astype(int)

    cases_col = next(
        (cols_lower[k] for k in ("dengue_casos", "casos", "casos_est") if k in cols_lower),
        None,
    )
    if cases_col is not None:
        work["_cases"] = pd.to_numeric(work[cases_col], errors="coerce").fillna(0)
        grouped = (
            work.groupby(["cod_ibge_6", "cod_ibge_7", "ano"], as_index=False)["_cases"]
            .sum()
            .rename(columns={"_cases": "dengue_casos"})
        )
    else:
        # Microdata: each row represents 1 notified case
        grouped = (
            work.groupby(["cod_ibge_6", "cod_ibge_7", "ano"], as_index=False)
            .size()
            .rename(columns={"size": "dengue_casos"})
        )

    grouped["dengue_casos"] = grouped["dengue_casos"].round().astype(int)
    return grouped


class OpenDataSUSConnector(BaseConnector):
    """Conector para dados municipais de dengue (OpenDATASUS/SINAN local ou API InfoDengue)."""

    metadata = SourceMetadata(
        source_id="opendatasus_dengue",
        name="OpenDATASUS / SINAN Dengue Municipal",
        provider="Ministerio da Saude / DATASUS",
        license_name="CC-BY-4.0 (Dados Abertos SUS)",
        attribution="Ministerio da Saude - OpenDATASUS / SINAN (e API InfoDengue)",
        url="https://opendatasus.saude.gov.br/",
        domain="saude_publica",
    )

    def __init__(
        self,
        *,
        fetcher: Callable[[str], str] | None = None,
        metadata: SourceMetadata | None = None,
    ) -> None:
        super().__init__(fetcher=fetcher or http_get_text, metadata=metadata)

    def _fetch_api_geocodes(self, geocodes: list[str], year: int) -> tuple[pd.DataFrame, str]:
        frames: list[pd.DataFrame] = []
        last_url = ""
        for code in geocodes:
            url = build_infodengue_url(code, year)
            last_url = url
            csv_text = self._fetcher(url)
            if not csv_text or not csv_text.strip():
                continue
            df = pd.read_csv(io.StringIO(csv_text))
            if not df.empty:
                _, cod7 = normalize_ibge_code(code)
                df["geocode"] = cod7
                frames.append(df)
        if not frames:
            return pd.DataFrame(columns=["cod_ibge_6", "cod_ibge_7", "ano", "dengue_casos"]), last_url
        combined = pd.concat(frames, ignore_index=True)
        return aggregate_sinan_dengue(combined), last_url

    def _fetch_sample_frame(
        self,
        *,
        limit: int,
        input_file: str | Path | None = None,
        geocodes: list[str] | None = None,
        year: int = 2022,
        **kwargs: Any,
    ) -> tuple[pd.DataFrame, str]:
        if input_file is not None:
            raw = _read_local_limited(input_file, limit=limit)
            return aggregate_sinan_dengue(raw), str(Path(input_file))

        sample_codes = (geocodes or ["3550308"])[: max(1, min(limit, 3))]
        return self._fetch_api_geocodes(sample_codes, year=year)

    def _fetch_full_frame(
        self,
        *,
        input_file: str | Path | None = None,
        geocodes: list[str] | None = None,
        year: int = 2022,
        **kwargs: Any,
    ) -> pd.DataFrame:
        if input_file is not None:
            raw = _read_local_limited(input_file, limit=None)
            return aggregate_sinan_dengue(raw)

        if not geocodes:
            raise ValueError("Informe input_file (CSV/Parquet SINAN) ou lista de geocodes para coleta completa.")
        frame, _ = self._fetch_api_geocodes(geocodes, year=year)
        return frame
