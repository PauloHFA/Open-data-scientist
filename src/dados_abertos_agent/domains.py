from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class DomainSpec:
    domain_id: str
    name: str
    outcome_col: str
    outcome_label: str
    numerator_col: str | None = None
    denominator_col: str | None = "populacao"
    rate_scale: float = 100_000.0
    min_count: int = 10
    is_health_domain: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


DOMAINS: dict[str, DomainSpec] = {
    "dengue": DomainSpec(
        domain_id="dengue",
        name="Dengue e Arboviroses Municipais",
        outcome_col="dengue_rate",
        outcome_label="Taxa de dengue por 100 mil",
        numerator_col="dengue_casos",
        denominator_col="populacao",
        rate_scale=100_000.0,
        min_count=10,
        is_health_domain=True,
    ),
    "csap_internacoes": DomainSpec(
        domain_id="csap_internacoes",
        name="Internacoes por Condicoes Sensiveis a Atencao Primaria (CSAP)",
        outcome_col="csap_rate",
        outcome_label="Taxa de internacoes CSAP por 10 mil",
        numerator_col="internacoes_csap",
        denominator_col="populacao",
        rate_scale=10_000.0,
        min_count=10,
        is_health_domain=True,
    ),
    "ideb_educacao": DomainSpec(
        domain_id="ideb_educacao",
        name="Desempenho Educacional (IDEB Municipal)",
        outcome_col="ideb",
        outcome_label="Nota IDEB (0 a 10)",
        numerator_col=None,
        denominator_col="populacao",
        rate_scale=1.0,
        min_count=0,
        is_health_domain=False,
    ),
    "trabalho_formal": DomainSpec(
        domain_id="trabalho_formal",
        name="Mercado de Trabalho Formal (CAGED/RAIS)",
        outcome_col="emprego_formal_rate",
        outcome_label="Vinculos formais por 1 mil habitantes",
        numerator_col="vinculos_formais",
        denominator_col="populacao",
        rate_scale=1_000.0,
        min_count=10,
        is_health_domain=False,
    ),
}


def resolve_domain(domain: str | DomainSpec | None = None) -> DomainSpec:
    if isinstance(domain, DomainSpec):
        return domain
    key = (domain or "dengue").strip().lower()
    if key not in DOMAINS:
        raise ValueError(f"Dominio desconhecido: {domain!r}. Disponiveis: {sorted(DOMAINS)}")
    return DOMAINS[key]
