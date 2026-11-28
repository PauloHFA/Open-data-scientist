# Cientista de Dados Autonomo

MVP auditavel para investigar relacionamentos em dados publicos municipais.
O dominio inicial e dengue, saneamento e clima, com dados locais de exemplo.

## Requisitos

- Python 3.11+
- Docker opcional para o modo sandbox

## Instalacao

```powershell
python -m venv .venv
. .venv/Scripts/Activate.ps1
python -m pip install -e ".[test]"
```

## Uso

```powershell
# Profiling do catalogo de dados (CSV ou Parquet via DuckDB)
dados-agent catalog data/sample/dengue_municipal.csv

# Pre-registro imutavel, analise, suavizacao Empirical Bayes, correcao BH e revisor adversario
dados-agent investigate data/sample/dengue_municipal.csv --hypothesis dengue_saneamento
dados-agent investigate data/sample/dengue_municipal.csv --hypothesis dengue_clima

# Relatorio de negativos
dados-agent negatives

# Aprovacao humana auditavel (exige --allow-exploratory para achados exploratorios)
dados-agent approve dengue_saneamento --reviewer "Seu Nome" --notes "Revisado" --allow-exploratory
```

Os resultados ficam em `artifacts/` e incluem catalogo, pre-registro imutavel,
resultado estatistico, auditoria de aprovacoes, relatorio Markdown, grafico PNG
(com supressao de contagens `< 10`) e notebook reproduzivel.

## Reproducao

```powershell
make reproduce
```

No Windows ou via Docker em sandbox sem rede, somente leitura e usuario nao-root:

```powershell
dados-agent investigate data/sample/dengue_municipal.csv --hypothesis dengue_saneamento --sandbox
```

Ou diretamente com `docker`:

```powershell
docker build -t dados-abertos-agent .
docker run --rm --network none --read-only --cap-drop ALL --security-opt no-new-privileges --tmpfs /tmp:rw,noexec,nosuid,size=64m --memory 1g --cpus 1 --pids-limit 128 -v "${PWD}/artifacts:/output:rw" dados-abertos-agent
```
