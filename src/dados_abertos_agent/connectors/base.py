from __future__ import annotations

import json
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import pandas as pd

DEFAULT_USER_AGENT = "open-data-scientist/0.2 (+https://github.com/PauloHFA/Open-data-scientist)"
_DISALLOWED_LICENSE_MARKERS = (
    "",
    "a confirmar",
    "unknown",
    "desconhecida",
    "proprietary",
    "restricted",
    "all rights reserved",
)


class LicenseValidationError(ValueError):
    """Levantada quando licenca ou atribuicao da fonte nao e valida para coleta."""


class SampleRequiredError(RuntimeError):
    """Levantada ao tentar download completo sem inspecao previa de amostra."""


@dataclass(frozen=True)
class SourceMetadata:
    source_id: str
    name: str
    provider: str
    license_name: str
    attribution: str
    url: str
    domain: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SamplePreview:
    source_id: str
    inspected_at: str
    source_url: str
    license_name: str
    attribution: str
    sample_rows: int
    columns: list[str]
    dtypes: dict[str, str]
    preview_records: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def write(self, output_dir: str | Path) -> Path:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"{self.source_id}_sample.json"
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        return path


def validate_license(metadata: SourceMetadata) -> None:
    lic = (metadata.license_name or "").strip().lower()
    attr = (metadata.attribution or "").strip()
    if not lic or any(marker and marker in lic for marker in _DISALLOWED_LICENSE_MARKERS):
        raise LicenseValidationError(
            f"Licenca invalida ou nao confirmada para '{metadata.source_id}': '{metadata.license_name}'"
        )
    if not attr or "nao informada" in attr.lower():
        raise LicenseValidationError(
            f"Atribuicao obrigatoria ausente para '{metadata.source_id}'"
        )


def ibge6_to_ibge7(code6: str) -> str:
    """Calcula o digito verificador oficial do IBGE para converter codigo de 6 para 7 digitos."""
    digits = "".join(ch for ch in str(code6).strip() if ch.isdigit())
    if len(digits) != 6:
        raise ValueError(f"Codigo IBGE de 6 digitos invalido: {code6!r}")
    weights = (1, 2, 1, 2, 1, 2)
    total = 0
    for ch, weight in zip(digits, weights):
        prod = int(ch) * weight
        total += (prod // 10) + (prod % 10)
    dv = (10 - (total % 10)) % 10
    return f"{digits}{dv}"


def normalize_ibge_code(code: str | int | float) -> tuple[str, str]:
    """Normaliza codigo municipal IBGE retornando (cod_ibge_6, cod_ibge_7)."""
    raw = str(code).strip()
    if raw.endswith(".0"):
        raw = raw[:-2]
    digits = "".join(ch for ch in raw if ch.isdigit())
    if len(digits) == 7:
        return digits[:6], digits
    if len(digits) == 6:
        return digits, ibge6_to_ibge7(digits)
    raise ValueError(f"Codigo IBGE municipal invalido (esperado 6 ou 7 digitos): {code!r}")


def http_get_text(url: str, *, timeout: int = 30) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": DEFAULT_USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
        encoding = resp.headers.get_content_charset() or "utf-8"
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            return raw.decode("latin-1", errors="replace")


def http_get_json(url: str, *, timeout: int = 30) -> Any:
    return json.loads(http_get_text(url, timeout=timeout))


class BaseConnector(ABC):
    """Classe base para conectores de dados publicos com licenca e amostra obrigatorias."""

    metadata: SourceMetadata

    def __init__(
        self,
        *,
        fetcher: Callable[[str], Any] | None = None,
        metadata: SourceMetadata | None = None,
    ) -> None:
        if metadata is not None:
            self.metadata = metadata
        self._fetcher = fetcher
        self._last_sample: SamplePreview | None = None

    def _build_preview(self, frame: pd.DataFrame, source_url: str) -> SamplePreview:
        safe_records = json.loads(frame.head(5).to_json(orient="records", force_ascii=False))
        return SamplePreview(
            source_id=self.metadata.source_id,
            inspected_at=datetime.now(timezone.utc).isoformat(),
            source_url=source_url,
            license_name=self.metadata.license_name,
            attribution=self.metadata.attribution,
            sample_rows=int(len(frame)),
            columns=list(frame.columns),
            dtypes={col: str(dtype) for col, dtype in frame.dtypes.items()},
            preview_records=safe_records,
        )

    def fetch_sample(
        self,
        *,
        limit: int = 20,
        output_dir: str | Path | None = None,
        **kwargs: Any,
    ) -> SamplePreview:
        validate_license(self.metadata)
        frame, source_url = self._fetch_sample_frame(limit=max(1, int(limit)), **kwargs)
        preview = self._build_preview(frame.head(int(limit)), source_url)
        self._last_sample = preview
        if output_dir is not None:
            preview.write(output_dir)
        return preview

    def fetch_full(
        self,
        *,
        require_sample: bool = True,
        sample_receipt: SamplePreview | str | Path | None = None,
        **kwargs: Any,
    ) -> pd.DataFrame:
        validate_license(self.metadata)
        if require_sample and self._last_sample is None:
            if sample_receipt is None:
                raise SampleRequiredError(
                    f"Inspecao previa de amostra obrigatoria antes do download completo de '{self.metadata.source_id}'. "
                    "Execute fetch_sample() primeiro."
                )
            if isinstance(sample_receipt, (str, Path)) and not Path(sample_receipt).exists():
                raise SampleRequiredError(f"Recibo de amostra nao encontrado: {sample_receipt}")
        return self._fetch_full_frame(**kwargs)

    @abstractmethod
    def _fetch_sample_frame(self, *, limit: int, **kwargs: Any) -> tuple[pd.DataFrame, str]:
        raise NotImplementedError

    @abstractmethod
    def _fetch_full_frame(self, **kwargs: Any) -> pd.DataFrame:
        raise NotImplementedError
