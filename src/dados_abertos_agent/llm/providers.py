from __future__ import annotations

import json
import os
import re
import time
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from typing import Any, Callable

# Approximate USD per 1M tokens (input, output) for cost tracking and budget guards
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4.1": (2.00, 8.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "claude-3-5-sonnet-latest": (3.00, 15.00),
    "claude-3-5-haiku-latest": (0.80, 4.00),
    "claude-sonnet-4-20250514": (3.00, 15.00),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.5-flash": (0.15, 0.60),
    "heuristic-primary-v1": (0.0, 0.0),
    "heuristic-adversarial-v1": (0.0, 0.0),
}

DEFAULT_PRICING_PER_1M = (1.00, 4.00)


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    in_rate, out_rate = MODEL_PRICING_PER_1M.get(model, DEFAULT_PRICING_PER_1M)
    return round((input_tokens * in_rate + output_tokens * out_rate) / 1_000_000.0, 6)


def _approx_tokens(text: str) -> int:
    return max(1, len(text) // 4)


@dataclass(frozen=True)
class LLMResponse:
    text: str
    provider: str
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_ms: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _post_json(url: str, headers: dict[str, str], payload: dict[str, Any], timeout: int = 60) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


class LLMProvider(ABC):
    provider_name: str
    model: str

    def __init__(self, model: str, *, poster: Callable[..., dict[str, Any]] | None = None) -> None:
        self.model = model
        self._poster = poster or _post_json

    @abstractmethod
    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        json_mode: bool = False,
        temperature: float = 0.2,
    ) -> LLMResponse:
        raise NotImplementedError


class OpenAICompatibleProvider(LLMProvider):
    provider_name = "openai"

    def __init__(
        self,
        model: str = "gpt-4.1-mini",
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        poster: Callable[..., dict[str, Any]] | None = None,
    ) -> None:
        super().__init__(model=model, poster=poster)
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        json_mode: bool = False,
        temperature: float = 0.2,
    ) -> LLMResponse:
        if not self.api_key and self._poster is _post_json:
            raise RuntimeError("OPENAI_API_KEY nao configurada para OpenAICompatibleProvider.")
        payload: dict[str, Any] = {
            "model": self.model,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        start = time.perf_counter()
        data = self._poster(f"{self.base_url}/chat/completions", headers, payload)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        text = data["choices"][0]["message"]["content"]
        usage = data.get("usage") or {}
        in_tok = int(usage.get("prompt_tokens") or _approx_tokens(system_prompt + user_prompt))
        out_tok = int(usage.get("completion_tokens") or _approx_tokens(text))
        return LLMResponse(
            text=text,
            provider=self.provider_name,
            model=self.model,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost_usd=estimate_cost_usd(self.model, in_tok, out_tok),
            latency_ms=round(elapsed_ms, 2),
        )


class AnthropicProvider(LLMProvider):
    provider_name = "anthropic"

    def __init__(
        self,
        model: str = "claude-3-5-sonnet-latest",
        *,
        api_key: str | None = None,
        base_url: str = "https://api.anthropic.com/v1",
        poster: Callable[..., dict[str, Any]] | None = None,
    ) -> None:
        super().__init__(model=model, poster=poster)
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        self.base_url = base_url.rstrip("/")

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        json_mode: bool = False,
        temperature: float = 0.2,
    ) -> LLMResponse:
        if not self.api_key and self._poster is _post_json:
            raise RuntimeError("ANTHROPIC_API_KEY nao configurada para AnthropicProvider.")
        payload = {
            "model": self.model,
            "max_tokens": 2048,
            "temperature": temperature,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
        }
        headers = {
            "Content-Type": "application/json",
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
        }
        start = time.perf_counter()
        data = self._poster(f"{self.base_url}/messages", headers, payload)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        blocks = data.get("content") or []
        text = "".join(block.get("text", "") for block in blocks if block.get("type") == "text")
        usage = data.get("usage") or {}
        in_tok = int(usage.get("input_tokens") or _approx_tokens(system_prompt + user_prompt))
        out_tok = int(usage.get("output_tokens") or _approx_tokens(text))
        return LLMResponse(
            text=text,
            provider=self.provider_name,
            model=self.model,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost_usd=estimate_cost_usd(self.model, in_tok, out_tok),
            latency_ms=round(elapsed_ms, 2),
        )


class GeminiProvider(LLMProvider):
    provider_name = "gemini"

    def __init__(
        self,
        model: str = "gemini-2.5-flash",
        *,
        api_key: str | None = None,
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        poster: Callable[..., dict[str, Any]] | None = None,
    ) -> None:
        super().__init__(model=model, poster=poster)
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "")
        self.base_url = base_url.rstrip("/")

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        json_mode: bool = False,
        temperature: float = 0.2,
    ) -> LLMResponse:
        if not self.api_key and self._poster is _post_json:
            raise RuntimeError("GEMINI_API_KEY nao configurada para GeminiProvider.")
        gen_cfg: dict[str, Any] = {"temperature": temperature}
        if json_mode:
            gen_cfg["responseMimeType"] = "application/json"
        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": gen_cfg,
        }
        headers = {"Content-Type": "application/json"}
        url = f"{self.base_url}/models/{self.model}:generateContent?key={self.api_key}"
        start = time.perf_counter()
        data = self._poster(url, headers, payload)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        candidates = data.get("candidates") or []
        parts = candidates[0]["content"]["parts"] if candidates else []
        text = "".join(p.get("text", "") for p in parts)
        usage = data.get("usageMetadata") or {}
        in_tok = int(usage.get("promptTokenCount") or _approx_tokens(system_prompt + user_prompt))
        out_tok = int(usage.get("candidatesTokenCount") or _approx_tokens(text))
        return LLMResponse(
            text=text,
            provider=self.provider_name,
            model=self.model,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost_usd=estimate_cost_usd(self.model, in_tok, out_tok),
            latency_ms=round(elapsed_ms, 2),
        )


class LocalHeuristicProvider(LLMProvider):
    """Provedor deterministico offline para demonstracao, CI e testes sem chave de API."""

    provider_name = "heuristic"

    def __init__(self, model: str = "heuristic-primary-v1", *, role: str = "primary") -> None:
        super().__init__(model=model)
        self.role = role

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        json_mode: bool = False,
        temperature: float = 0.2,
    ) -> LLMResponse:
        start = time.perf_counter()
        in_tok = _approx_tokens(system_prompt + user_prompt)
        lower_sys = system_prompt.lower()

        if "propor hipoteses" in lower_sys or "propose hypotheses" in lower_sys:
            text = self._propose_hypotheses(user_prompt)
        elif "revisor adversario" in lower_sys or "adversarial reviewer" in lower_sys:
            text = self._adversarial_critique(user_prompt)
        else:
            text = self._generate_code(user_prompt)

        out_tok = _approx_tokens(text)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return LLMResponse(
            text=text,
            provider=self.provider_name,
            model=self.model,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost_usd=estimate_cost_usd(self.model, in_tok, out_tok),
            latency_ms=round(elapsed_ms, 2),
        )

    def _propose_hypotheses(self, user_prompt: str) -> str:
        match = re.search(r"CONTEXT_JSON:\s*(\{.*\})", user_prompt, flags=re.DOTALL)
        ctx = json.loads(match.group(1)) if match else {}
        available = ctx.get("candidate_exposures", [])
        tested = set(ctx.get("tested_exposures", []))
        count = int(ctx.get("count", 3))

        templates = {
            "saneamento": (
                "dengue_saneamento",
                "Municipios com menor cobertura de saneamento apresentam maior taxa de dengue?",
                -1,
                "Menor saneamento pode favorecer acumulo de agua parada e proliferacao vetorial.",
            ),
            "coleta_lixo": (
                "dengue_coleta_lixo",
                "Municipios com menor cobertura de coleta de lixo apresentam maior taxa de dengue?",
                -1,
                "Residuos solidos nao coletados acumulam agua e servem de criadouro do vetor.",
            ),
            "agua_encanada": (
                "dengue_agua_encanada",
                "Municipios com menor acesso a agua encanada apresentam maior taxa de dengue?",
                -1,
                "Abastecimento irregular induz armazenamento domestico de agua em reservatorios abertos.",
            ),
            "temperatura": (
                "dengue_clima",
                "Municipios com maior temperatura apresentam maior taxa de dengue?",
                1,
                "Temperaturas elevadas aceleram o ciclo reprodutivo do Aedes aegypti.",
            ),
            "precipitacao": (
                "dengue_precipitacao",
                "Municipios com maior precipitacao anual apresentam maior taxa de dengue?",
                1,
                "Maior volume de chuvas tende a aumentar criadouros potenciais do vetor.",
            ),
            "umidade": (
                "dengue_umidade",
                "Municipios com maior umidade relativa apresentam maior taxa de dengue?",
                1,
                "Umidade mais alta prolonga a sobrevida do mosquito adulto.",
            ),
            "cobertura_esf": (
                "dengue_cobertura_esf",
                "Municipios com menor cobertura da Estrategia Saude da Familia apresentam maior taxa de dengue?",
                -1,
                "Maior presenca de atencao primaria pode fortalecer acoes preventivas e vigilancia local.",
            ),
            "leitos_por_10k": (
                "dengue_leitos",
                "Municipios com menos leitos por 10 mil habitantes apresentam maior taxa de dengue?",
                -1,
                "Infraestrutura hospitalar reduzida pode correlacionar-se com menor capacidade de resposta sanitaria.",
            ),
            "alagamentos": (
                "dengue_alagamentos",
                "Municipios com maior frequencia de alagamentos apresentam maior taxa de dengue?",
                1,
                "Eventos de alagamento criam colecoes hidricas propicias ao Aedes aegypti.",
            ),
            "vulnerabilidade_social": (
                "dengue_vulnerabilidade",
                "Municipios com maior indice de vulnerabilidade social apresentam maior taxa de dengue?",
                1,
                "Vulnerabilidade urbana concentra precariedade habitacional e de drenagem.",
            ),
            "renda": (
                "dengue_renda",
                "Municipios com menor renda media apresentam maior taxa de dengue?",
                -1,
                "Desigualdade socioeconomica pode refletir vulnerabilidade urbana e acesso desigual a infraestrutura.",
            ),
            "pib_per_capita": (
                "dengue_pib_pc",
                "Municipios com menor PIB per capita apresentam maior taxa de dengue?",
                -1,
                "Menor dinamismo economico pode limitar investimento em infraestrutura urbana.",
            ),
            "escolaridade": (
                "dengue_escolaridade",
                "Municipios com menor escolaridade media apresentam maior taxa de dengue?",
                -1,
                "Menor escolaridade pode associar-se a determinantes sociais da exposicao ambiental.",
            ),
            "gasto_saude_pc": (
                "dengue_gasto_saude",
                "Municipios com menor gasto em saude per capita apresentam maior taxa de dengue?",
                -1,
                "Menor investimento municipal em saude pode reduzir capacidade de controle vetorial.",
            ),
            "area_verde": (
                "dengue_area_verde",
                "Municipios com menor cobertura de area verde apresentam maior taxa de dengue?",
                -1,
                "Ilhas de calor urbanas com menos vegetacao podem favorecer microclima do vetor.",
            ),
            "acesso_internet": (
                "dengue_internet",
                "Municipios com menor acesso a internet apresentam maior taxa de dengue?",
                -1,
                "Proxy socioeconomica de conectividade e acesso a alertas de vigilancia.",
            ),
            "idade_mediana": (
                "dengue_idade_mediana",
                "Municipios com menor idade mediana apresentam maior taxa de dengue?",
                -1,
                "Estrutura etaria distinta pode alterar padroes de mobilidade e exposicao.",
            ),
        }

        proposals = []
        for col in available:
            if col in tested:
                continue
            if col in templates:
                hid, q, direction, rationale = templates[col]
            else:
                slug = re.sub(r"[^a-z0-9_]+", "_", col.lower()).strip("_")
                hid = f"dengue_{slug}"
                q = f"Existe associacao ecologica entre {col} e taxa municipal de dengue?"
                direction = 1
                rationale = f"Investigacao exploratoria pre-registrada para a variavel numerica '{col}'."
            proposals.append(
                {
                    "hypothesis_id": hid,
                    "question": q,
                    "exposure": col,
                    "outcome": "dengue_rate",
                    "expected_direction": direction,
                    "alpha": 0.05,
                    "rationale": rationale,
                }
            )
            if len(proposals) >= count:
                break
        return json.dumps({"hypotheses": proposals}, ensure_ascii=False)

    def _generate_code(self, user_prompt: str) -> str:
        match = re.search(r"SPEC_JSON:\s*(\{.*\})", user_prompt, flags=re.DOTALL)
        spec = json.loads(match.group(1)) if match else {}
        exposure = spec.get("exposure", "saneamento")
        hypothesis_id = spec.get("hypothesis_id", "custom")
        code = f"""import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

data_path = Path(os.environ["AGENT_DATA_PATH"])
output_path = Path(os.environ["AGENT_OUTPUT_JSON"])

if data_path.suffix.lower() == ".parquet":
    df = pd.read_parquet(data_path)
else:
    df = pd.read_csv(data_path)

df["populacao"] = pd.to_numeric(df["populacao"], errors="coerce")
df["dengue_casos"] = pd.to_numeric(df["dengue_casos"], errors="coerce")
df = df[(df["populacao"] > 0) & (df["dengue_casos"] >= 10)].copy()
df["dengue_rate"] = df["dengue_casos"] * 100000.0 / df["populacao"]
df["log_populacao"] = np.log(df["populacao"])

covs = ["log_populacao"]
if "renda" in df.columns and "{exposure}" != "renda" and df["renda"].dropna().nunique() > 1:
    covs.insert(0, "renda")

cols = ["dengue_rate", "{exposure}", *covs]
model_df = df.dropna(subset=cols).copy()
X = sm.add_constant(model_df[["{exposure}", *covs]], has_constant="add")
fit = sm.OLS(model_df["dengue_rate"], X).fit(cov_type="HC3")

payload = {{
    "hypothesis_id": "{hypothesis_id}",
    "n": int(fit.nobs),
    "coefficient": float(fit.params["{exposure}"]),
    "p_value_hc3": float(fit.pvalues["{exposure}"]),
    "r_squared": float(fit.rsquared),
}}
output_path.parent.mkdir(parents=True, exist_ok=True)
output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
"""
        return json.dumps({"code": code, "notes": "Script OLS com supressao < 10 e erros HC3."}, ensure_ascii=False)

    def _adversarial_critique(self, user_prompt: str) -> str:
        match = re.search(r"REVIEW_JSON:\s*(\{.*\})", user_prompt, flags=re.DOTALL)
        ctx = json.loads(match.group(1)) if match else {}
        det_confirmed = bool(ctx.get("deterministic_confirmed", False))
        max_vif = ctx.get("max_vif")
        evidence = ctx.get("evidence", "exploratorio")
        n_obs = int(ctx.get("n", 0))

        critiques: list[str] = []
        omitted = ["densidade demografica", "cobertura de vigilancia epidemiologica", "subnotificacao municipal"]
        if max_vif is not None and float(max_vif) > 10.0:
            critiques.append(
                f"Multicolinearidade severa detectada (VIF={float(max_vif):.2f}): dificil isolar efeito da exposicao."
            )
        if n_obs < 15:
            critiques.append(f"Amostra municipal pequena (N={n_obs}) aumenta sensibilidade a outliers ecologicos.")
        if not det_confirmed:
            critiques.append("O resultado nao sobreviveu as checagens deterministicas de robustez (HC3/LOO/direcao).")

        verdict = "confirmado" if det_confirmed and not critiques else "ressalvas" if det_confirmed else "reprovado"
        cap = evidence if det_confirmed else "exploratorio"
        return json.dumps(
            {
                "verdict": verdict,
                "critiques": critiques or ["Sem falhas criticas de codigo ou vazamento; manter cautela ecologica."],
                "omitted_variables": omitted,
                "reverse_causality_notes": (
                    "Dados transversais/ecologicos nao descartam mudancas reativas de politicas publicas apos surtos."
                ),
                "ecological_fallacy_ok": True,
                "recommended_evidence_cap": cap,
            },
            ensure_ascii=False,
        )


def build_provider(
    provider_name: str = "heuristic",
    *,
    model: str | None = None,
    role: str = "primary",
    api_key: str | None = None,
    base_url: str | None = None,
) -> LLMProvider:
    name = provider_name.strip().lower()
    if name == "heuristic":
        default_model = "heuristic-adversarial-v1" if role == "adversarial" else "heuristic-primary-v1"
        return LocalHeuristicProvider(model=model or default_model, role=role)
    if name == "openai":
        return OpenAICompatibleProvider(model=model or "gpt-4.1-mini", api_key=api_key, base_url=base_url)
    if name == "anthropic":
        return AnthropicProvider(model=model or "claude-3-5-sonnet-latest", api_key=api_key)
    if name == "gemini":
        return GeminiProvider(model=model or "gemini-2.5-flash", api_key=api_key)
    raise ValueError(f"Provedor LLM desconhecido: {provider_name}")
