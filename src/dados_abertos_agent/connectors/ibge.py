from __future__ import annotations

from typing import Any, Callable

import pandas as pd

from dados_abertos_agent.connectors.base import (
    BaseConnector,
    SourceMetadata,
    http_get_json,
    normalize_ibge_code,
)

SIDRA_PRESETS: dict[str, dict[str, str]] = {
    "populacao": {
        "table": "4714",
        "variable": "93",
        "period": "2022",
        "column_name": "populacao",
        "description": "Populacao residente por municipio (Censo 2022 - IBGE SIDRA)",
    },
    "pib_per_capita": {
        "table": "5938",
        "variable": "37",
        "period": "2021",
        "column_name": "renda",
        "description": "PIB a precos correntes / proxy socioeconomica municipal (IBGE SIDRA)",
    },
    "saneamento": {
        "table": "6805",
        "variable": "1000381",
        "period": "2022",
        "column_name": "saneamento",
        "description": "Percentual de domicilios com rede geral de esgoto (Censo 2022 - IBGE SIDRA)",
    },
}

UF_CODES: dict[str, str] = {
    "RO": "11", "AC": "12", "AM": "13", "RR": "14", "PA": "15", "AP": "16", "TO": "17",
    "MA": "21", "PI": "22", "CE": "23", "RN": "24", "PB": "25", "PE": "26", "AL": "27",
    "SE": "28", "BA": "29", "MG": "31", "ES": "32", "RJ": "33", "SP": "35", "PR": "41",
    "SC": "42", "RS": "43", "MS": "50", "MT": "51", "GO": "52", "DF": "53",
}

_SIDRA_MISSING = {"", "-", "..", "...", "X"}


def build_sidra_url(
    *,
    table: str,
    variable: str,
    period: str = "last",
    uf: str | None = None,
) -> str:
    if uf:
        uf_upper = uf.strip().upper()
        uf_code = UF_CODES.get(uf_upper, uf_upper)
        geo = f"in n3 {uf_code}"
    else:
        geo = "all"
    return (
        f"https://apisidra.ibge.gov.br/values/t/{table}/n6/{geo}"
        f"/v/{variable}/p/{period}?formato=json"
    )


def parse_sidra_records(payload: list[dict[str, Any]], value_column: str = "valor") -> pd.DataFrame:
    if not payload or len(payload) < 2:
        return pd.DataFrame(columns=["cod_ibge_6", "cod_ibge_7", "municipio", "uf", "ano", value_column])

    rows: list[dict[str, Any]] = []
    # SIDRA JSON returns metadata labels in row 0 and actual observations in payload[1:]
    for item in payload[1:]:
        code_raw = item.get("D1C") or item.get("NC")
        name_raw = str(item.get("D1N") or "").strip()
        year_raw = item.get("D3C") or item.get("D2C")
        val_raw = str(item.get("V") or "").strip()

        if not code_raw:
            continue
        try:
            cod6, cod7 = normalize_ibge_code(code_raw)
        except ValueError:
            continue

        uf = None
        municipio = name_raw
        if " - " in name_raw:
            municipio, uf = [part.strip() for part in name_raw.rsplit(" - ", 1)]

        if val_raw in _SIDRA_MISSING:
            value: float | None = None
        else:
            try:
                value = float(val_raw.replace(",", "."))
            except ValueError:
                value = None

        try:
            ano = int(str(year_raw)[:4]) if year_raw is not None else None
        except ValueError:
            ano = None

        rows.append(
            {
                "cod_ibge_6": cod6,
                "cod_ibge_7": cod7,
                "municipio": municipio,
                "uf": uf,
                "ano": ano,
                value_column: value,
            }
        )
    return pd.DataFrame(rows)


class IBGESidraConnector(BaseConnector):
    """Conector para a API SIDRA do IBGE (populacao, PIB, saneamento municipal)."""

    metadata = SourceMetadata(
        source_id="ibge_sidra",
        name="IBGE SIDRA Municipal",
        provider="IBGE",
        license_name="CC-BY-4.0 (Dados Abertos IBGE)",
        attribution="IBGE - Instituto Brasileiro de Geografia e Estatistica (API SIDRA)",
        url="https://apisidra.ibge.gov.br/",
        domain="socioeconomico",
    )

    def __init__(
        self,
        *,
        fetcher: Callable[[str], Any] | None = None,
        metadata: SourceMetadata | None = None,
    ) -> None:
        super().__init__(fetcher=fetcher or http_get_json, metadata=metadata)

    def _resolve_params(
        self,
        *,
        preset: str | None = "populacao",
        table: str | None = None,
        variable: str | None = None,
        period: str | None = None,
        value_column: str | None = None,
    ) -> tuple[str, str, str, str]:
        base = SIDRA_PRESETS.get(preset or "", {})
        t = table or base.get("table")
        v = variable or base.get("variable")
        p = period or base.get("period", "last")
        col = value_column or base.get("column_name", "valor")
        if not t or not v:
            raise ValueError("Informe um preset valido (populacao, pib_per_capita, saneamento) ou table + variable.")
        return str(t), str(v), str(p), str(col)

    def _fetch_sample_frame(
        self,
        *,
        limit: int,
        preset: str | None = "populacao",
        table: str | None = None,
        variable: str | None = None,
        period: str | None = None,
        uf: str | None = "SE",
        value_column: str | None = None,
        **kwargs: Any,
    ) -> tuple[pd.DataFrame, str]:
        t, v, p, col = self._resolve_params(
            preset=preset, table=table, variable=variable, period=period, value_column=value_column
        )
        # Default sample queries a small UF (SE) to avoid pulling all 5,570 municipalities on inspection
        url = build_sidra_url(table=t, variable=v, period=p, uf=uf or "SE")
        payload = self._fetcher(url)
        frame = parse_sidra_records(payload, value_column=col).head(limit)
        return frame, url

    def _fetch_full_frame(
        self,
        *,
        preset: str | None = "populacao",
        table: str | None = None,
        variable: str | None = None,
        period: str | None = None,
        uf: str | None = None,
        value_column: str | None = None,
        **kwargs: Any,
    ) -> pd.DataFrame:
        t, v, p, col = self._resolve_params(
            preset=preset, table=table, variable=variable, period=period, value_column=value_column
        )
        url = build_sidra_url(table=t, variable=v, period=p, uf=uf)
        payload = self._fetcher(url)
        return parse_sidra_records(payload, value_column=col)
