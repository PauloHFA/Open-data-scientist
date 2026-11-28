from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from dados_abertos_agent.connectors.base import (
    BaseConnector,
    SourceMetadata,
    http_get_json,
    normalize_ibge_code,
)

INMET_STATIONS_URL = "https://apitempo.inmet.gov.br/estacoes/T"


def parse_inmet_csv(
    path_or_text: str | Path,
    *,
    limit_rows: int | None = None,
    cod_ibge: str | None = None,
    uf: str | None = None,
    municipio: str | None = None,
) -> pd.DataFrame:
    """Le arquivo CSV historico padrao INMET (cabecalho de metadados + separador ';' + virgula decimal)."""
    if isinstance(path_or_text, Path) or (
        isinstance(path_or_text, str) and "\n" not in path_or_text and Path(path_or_text).exists()
    ):
        raw_bytes = Path(path_or_text).read_bytes()
        try:
            text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError:
            text = raw_bytes.decode("latin-1", errors="replace")
    else:
        text = str(path_or_text)

    lines = text.splitlines()
    header_idx = 0
    meta_uf = uf
    meta_estacao = municipio
    for idx, line in enumerate(lines[:20]):
        upper = line.upper()
        if upper.startswith("UF:"):
            parts = line.split(";")
            if len(parts) >= 2 and parts[1].strip():
                meta_uf = meta_uf or parts[1].strip()
        elif upper.startswith("ESTACAO:") or upper.startswith("ESTAÇÃO:"):
            parts = line.split(";")
            if len(parts) >= 2 and parts[1].strip():
                meta_estacao = meta_estacao or parts[1].strip()
        if upper.startswith("DATA") and ";" in line:
            header_idx = idx
            break

    body_lines = lines[header_idx:]
    if limit_rows is not None:
        body_lines = body_lines[: 1 + int(limit_rows)]

    df = pd.read_csv(
        io.StringIO("\n".join(body_lines)),
        sep=";",
        decimal=",",
        na_values=["", "-9999", "-9999.0", "-9999,0"],
    )
    if df.empty:
        return pd.DataFrame(
            columns=["cod_ibge_6", "cod_ibge_7", "municipio", "uf", "ano", "temperatura", "precipitacao"]
        )

    date_col = next((c for c in df.columns if c.upper().startswith("DATA")), None)
    temp_col = next(
        (
            c
            for c in df.columns
            if "TEMPERATURA" in c.upper() and ("BULBO SECO" in c.upper() or "MEDIA" in c.upper() or c.lower() == "temperatura")
        ),
        None,
    )
    if temp_col is None:
        temp_col = next((c for c in df.columns if "TEMP" in c.upper()), None)
    rain_col = next(
        (c for c in df.columns if "PRECIPIT" in c.upper() or "CHUVA" in c.upper()),
        None,
    )

    if date_col is None or temp_col is None:
        raise ValueError("Colunas obrigatorias de data ou temperatura ausentes no CSV do INMET.")

    work = pd.DataFrame()
    parsed_dates = pd.to_datetime(df[date_col], errors="coerce", format="mixed")
    work["ano"] = parsed_dates.dt.year
    work["temperatura"] = pd.to_numeric(df[temp_col], errors="coerce")
    work["precipitacao"] = pd.to_numeric(df[rain_col], errors="coerce") if rain_col else 0.0
    work = work.dropna(subset=["ano", "temperatura"]).copy()
    work["ano"] = work["ano"].astype(int)

    grouped = (
        work.groupby("ano", as_index=False)
        .agg(temperatura=("temperatura", "mean"), precipitacao=("precipitacao", "sum"))
    )
    cod6, cod7 = (normalize_ibge_code(cod_ibge) if cod_ibge else (None, None))
    grouped.insert(0, "uf", meta_uf)
    grouped.insert(0, "municipio", meta_estacao)
    grouped.insert(0, "cod_ibge_7", cod7)
    grouped.insert(0, "cod_ibge_6", cod6)
    return grouped


class INMETConnector(BaseConnector):
    """Conector para estacoes e series climaticas historicas do INMET."""

    metadata = SourceMetadata(
        source_id="inmet_clima",
        name="INMET Estacoes e Clima Municipal",
        provider="INMET",
        license_name="CC-BY-4.0 (Dados Abertos INMET)",
        attribution="INMET - Instituto Nacional de Meteorologia",
        url="https://portal.inmet.gov.br/dadoshistoricos",
        domain="clima",
    )

    def __init__(
        self,
        *,
        fetcher: Callable[[str], Any] | None = None,
        metadata: SourceMetadata | None = None,
    ) -> None:
        super().__init__(fetcher=fetcher or http_get_json, metadata=metadata)

    def _fetch_stations_frame(self, *, uf: str | None = None, limit: int | None = None) -> pd.DataFrame:
        payload = self._fetcher(INMET_STATIONS_URL)
        rows = []
        for item in payload:
            st_uf = str(item.get("SG_ESTADO") or "").strip().upper()
            if uf and st_uf != uf.strip().upper():
                continue
            rows.append(
                {
                    "station_code": item.get("CD_ESTACAO"),
                    "municipio": item.get("DC_NOME"),
                    "uf": st_uf,
                    "situacao": item.get("CD_SITUACAO"),
                    "latitude": pd.to_numeric(item.get("VL_LATITUDE"), errors="coerce"),
                    "longitude": pd.to_numeric(item.get("VL_LONGITUDE"), errors="coerce"),
                }
            )
            if limit is not None and len(rows) >= limit:
                break
        return pd.DataFrame(rows)

    def _fetch_sample_frame(
        self,
        *,
        limit: int,
        input_file: str | Path | None = None,
        cod_ibge: str | None = None,
        uf: str | None = None,
        **kwargs: Any,
    ) -> tuple[pd.DataFrame, str]:
        if input_file is not None:
            frame = parse_inmet_csv(input_file, limit_rows=limit, cod_ibge=cod_ibge, uf=uf)
            return frame, str(Path(input_file))
        frame = self._fetch_stations_frame(uf=uf, limit=limit)
        return frame, INMET_STATIONS_URL

    def _fetch_full_frame(
        self,
        *,
        input_file: str | Path | None = None,
        cod_ibge: str | None = None,
        uf: str | None = None,
        **kwargs: Any,
    ) -> pd.DataFrame:
        if input_file is not None:
            return parse_inmet_csv(input_file, limit_rows=None, cod_ibge=cod_ibge, uf=uf)
        return self._fetch_stations_frame(uf=uf, limit=None)
