# Plano de Implementacao

## Arquitetura

- `catalog`: perfil de metadados e qualidade dos dados.
- `preregistration`: especificacao imutavel criada antes da analise.
- `analysis`: modelo estatistico primario e sensibilidade.
- `adversarial`: reexecucao independente e verificacao de consistencia.
- `reporting`: notebook, Markdown e memoria de hipoteses.
- `sandbox`: execucao Docker sem rede e com filesystem somente leitura.

## Fases

1. Fundacao local e dados de exemplo.
2. Pre-registro, perfil e memoria persistente.
3. Analise ajustada, correcao multipla e sensibilidade.
4. Revisor adversario e reproducao.
5. Relatorios, notebook e artefatos.
6. Sandbox Docker e limites de recursos.
7. Testes, documentacao e 20 execucoes piloto.

## Hipoteses do MVP

- Municípios com menor saneamento apresentam maior taxa padronizada de dengue.
- Municipios mais quentes apresentam maior taxa padronizada de dengue.

O modelo ajusta por populacao e renda quando disponiveis. O pre-registro fixa
a variavel explicativa, o teste, o nivel alfa e a sensibilidade esperada.

## Evidencia

- `exploratorio`: associacao inicial sem sobrevivencia ao teste adversario.
- `robusto`: resultado primario e sensibilidade apontam na mesma direcao.
- `replicado`: resultado confirmado em outro periodo ou segunda base.

Nenhum desses rotulos autoriza conclusao causal ou recomendacao clinica.

