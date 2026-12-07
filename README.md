# Fatores associados à doença cardíaca (sono, estresse e aprendizado de máquina)

Trabalho Interdisciplinar I – Sistemas Inteligentes · Ciência de Dados, PUC Minas (Praça da Liberdade)
Professor: Gabriel Barbosa da Fonseca

**Pergunta orientada a dados:** as horas de sono e o nível de estresse, combinados aos demais atributos da base, são capazes de prever a presença de doença cardíaca, e como essa capacidade varia entre algoritmos de classificação?

**Resultado principal:** a Regressão Logística teve o melhor desempenho no teste (acurácia 76,9%, AUC 0,848), seguida pelo Random Forest (76,3%; 0,839) e pela Árvore de Decisão (73,7%; 0,808). Sono e estresse se associam à doença na direção esperada, mas isoladamente classificam pouco (AUC 0,54–0,56).

> A base é **sintética** (THALLA, 2026). Os resultados são acadêmicos: não indicam causalidade nem uso diagnóstico.

## Estrutura

```
relatorio_final.md        Relatório final (Sprint 5)
roteiro_pitch.md          Roteiro do vídeo de apresentação (pitch)
dados/                    Base final (96.847 registros) e, em dados/original/, a base bruta (100.000)
codigo/                   Scripts (outliers, EDA, Sprint 3, Sprint 4)
resultados/               Tabelas de métricas, buscas de hiperparâmetros, odds ratios etc.
imagens/                  Figuras usadas nos relatórios
docs/                     Documentação das Sprints 1 a 4
```

## Como reproduzir

Requer Python 3.10 ou superior. Na raiz do repositório:

```bash
pip install -r requirements.txt

python codigo/tratar_outliers.py          # 1. remove outliers (IQR): original -> dados/heart_disease_prediction_2026.csv
python codigo/sprint3_preparacao.py       # 2. qualidade, correlações, conversões (tabelas da Sprint 3)
python codigo/sprint3_classificacao.py    # 3. classificação antes/depois do pré-processamento, sono e estresse
python codigo/gerar_eda.py                # 4. estatísticas descritivas e gráfico exploratório
python codigo/sprint4_modelos.py tudo     # 5. busca de hiperparâmetros, avaliação, bootstrap, McNemar, ablação
```

- A divisão treino/teste usa `random_state=42` em todos os scripts; os resultados são reprodutíveis.
- A etapa 5 leva alguns minutos (mais em computadores com poucos núcleos). Ela pode ser executada por partes: `busca-dt-lr`, `busca-rf` (retoma de onde parou se for interrompida) e `avaliacao`.
- `sprint3_classificacao.py` foi produzido por outro integrante do grupo e adaptado apenas aos caminhos do repositório; os resultados reproduzem exatamente os entregues na Sprint 3.
- O arquivo de trabalho é `dados/heart_disease_prediction_2026.csv` (já sem *outliers*). Rodar o passo 1 gera esse mesmo arquivo a partir da base bruta.

## Documentação por sprint

| Sprint | Arquivo |
|---|---|
| 1 – Problema e contexto | `docs/Sprint1.md` |
| 2 – Exploração e primeiros modelos | `docs/Sprint2.docx` |
| 3 – Preparação e transformação dos dados | `docs/sprint3_preparacao_dados.md` |
| 4 – Modelos treinados e ajustados | `docs/sprint4_modelos.md` |
| 5 – Relatório final e pitch | `relatorio_final.md`, `roteiro_pitch.md` |

## Integrantes

Arthur Pires Farnetti · Bruno Pereira Barros · Laura Felippetto Nani · Millena Ribeiro de Amorim Honorato · Wander Buzatti Sfredo Santos

[Dowload README.md](https://github.com/user-attachments/files/35987362/README.md)
