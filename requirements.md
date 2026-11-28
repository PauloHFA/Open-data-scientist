# Requisitos de Implementacao

## Objetivo

Construir um agente de investigacao em dados publicos que pre-registre hipoteses,
execute analises em ambiente isolado, aplique checagens estatisticas, passe por
revisao adversaria e publique somente com aprovacao humana.

## Dominios iniciais

- Dengue municipal
- OpenDATASUS, IBGE/SIDRA e INMET
- Ampliacao posterior para educacao, mercado de trabalho e outras fontes

## Requisitos funcionais

1. Catalogar arquivos ou fontes com metadados, dicionario, cobertura, licenca,
   tipos, nulos, cardinalidade e periodo.
2. Gerar uma amostra antes de qualquer download completo.
3. Criar pre-registro escrito antes de calcular resultados.
4. Executar analises Python/pandas/DuckDB/statsmodels.
5. Limitar tentativas de depuracao e registrar todas as execucoes.
6. Ajustar por populacao e renda quando estiverem disponiveis.
7. Corrigir testes multiplos com Benjamini-Hochberg.
8. Executar teste de sensibilidade e suavizacao de taxas pequenas.
9. Reexecutar o fluxo em modo adversario e verificar reproducao.
10. Gerar notebook e Markdown com texto, graficos, limitacoes e selo de evidencia.
11. Registrar todas as hipoteses, incluindo negativas.
12. Exigir aprovacao humana antes da publicacao.
13. Versionar dados, seeds, licencas e comando de reproducao.
14. Medir custo por investigacao e taxa de aprovacao adversaria.

## Criterios de aceite do MVP

- Uma investigacao gera pre-registro antes do calculo.
- Um CSV gera perfil completo no catalogo.
- A analise calcula efeito, intervalo, valor-p e correcao por testes multiplos.
- Hipoteses negativas nao sao excluidas da memoria.
- O revisor adversario reprova ou confirma o achado com uma justificativa.
- O notebook e o relatório mostram limites ecologicos e cautelas de saude publica.
- Resultados pequenos o suficiente para reidentificacao sao suprimidos.
- Execucao Docker usa rede desativada, sistema somente leitura e limites.

## Criterios de seguranca

- Nunca executar codigo externo sem sandbox.
- Nao fornecer rede nem segredos ao sandbox.
- Limitar CPU, memoria, tempo e processos.
- Validar licenca e atribuicao antes da coleta.
- Nunca apresentar correlacao como conclusao causal ou clinica.

