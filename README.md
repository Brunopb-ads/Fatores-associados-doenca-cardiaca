# Fatores associados à doença cardíaca

_Investigando a influência do sono, do estresse e de fatores clínicos na ocorrência de doenças cardíacas por meio de aprendizado de máquina_

Trabalho do curso de **Ciência de Dados** da PUC Minas que investiga como as horas de sono e o nível de estresse estão associados à presença de doença cardíaca e em que medida esses fatores, combinados com características clínicas, demográficas e comportamentais, contribuem para a previsão da doença por modelos de aprendizado de máquina.

📄 **Documentação completa:** o relatório final traz o problema investigado, os objetivos do estudo, a descrição dos dados utilizados, a análise exploratória, o pré-processamento, os modelos desenvolvidos, os resultados obtidos e as referências bibliográficas.

---

## Principais resultados

| | Resultado |
|---|---|
| **Melhor modelo** | A Regressão Logística apresentou o melhor desempenho, com **76,9% de acurácia** e **AUC = 0,848**. |
| **Sono e estresse importam, mas pouco** | Dormir menos e apresentar níveis mais elevados de estresse estão associados a maior probabilidade de doença cardíaca, porém isoladamente possuem baixo poder preditivo. |
| **Predição baseada apenas em sono e estresse** | Modelos utilizando somente essas variáveis obtiveram AUC entre **0,54 e 0,56**, valor próximo ao acaso. |
| **Fatores clínicos predominam** | Idade, hipertensão, diabetes, frequência cardíaca máxima e alterações eletrocardiográficas possuem impacto muito maior na predição. |
| **Importância das variáveis** | No Random Forest, sono e estresse apareceram apenas na 11ª e 12ª posições entre os atributos mais importantes. |
| **Capacidade preditiva real** | O desempenho dos modelos é explicado principalmente pelos fatores clínicos tradicionais, e não pelos fatores comportamentais isoladamente. |

### Desempenho dos modelos

| Modelo | Acurácia | F1-Score | AUC |
|---|---|---|---|
| **Regressão Logística** | **76,9%** | **0,738** | **0,848** |
| Random Forest | 76,3% | 0,730 | 0,839 |
| Árvore de Decisão | 73,7% | 0,699 | 0,808 |

### Principais fatores associados

| Fator | Associação observada |
|---|---|
| **Idade** | Principal fator associado à doença cardíaca |
| **Hipertensão** | Associação positiva relevante |
| **Diabetes** | Associação positiva relevante |
| **ST Depression** | Forte contribuição para os modelos |
| **Frequência cardíaca máxima** | Relação importante com a predição |
| **Horas de sono** | Associação negativa com a presença da doença |
| **Estresse** | Associação positiva com a presença da doença |

As análises mostraram que o sono e o estresse seguem a direção indicada pela literatura médica, porém representam uma parcela relativamente pequena do poder preditivo dos modelos quando comparados aos fatores clínicos tradicionais.

---

_Importância das variáveis calculada pelo modelo Random Forest, destacando a predominância de atributos clínicos em relação ao sono e ao estresse._

![Importância das variáveis](imagens/fig10_importancia_rf_otimizado.png)

_Comparação das curvas ROC dos modelos avaliados após otimização dos hiperparâmetros._

![Curvas ROC](imagens/fig8_roc_otimizados.png)

_Matrizes de confusão dos modelos utilizados no estudo._

![Matrizes de Confusão](imagens/fig9_matrizes_otimizados.png)

**Limitações.** Os modelos analisam associações estatísticas, não relações causais. A base utilizada é sintética e foi criada para fins educacionais. Os resultados não devem ser utilizados para diagnóstico clínico e refletem apenas os padrões presentes nos dados analisados.

---

## Dados

| Base | Fonte | Uso |
|---|---|---|
| Heart Disease Prediction Dataset 2026 | Mohan Krishna Thalla (GitHub) | Base principal do estudo |
| Dados clínicos, demográficos e comportamentais sintéticos | Inclusos na base | Variáveis explicativas |
| Variável alvo `heart_disease` | Inclusa na base | Presença ou ausência de doença cardíaca |

### Características da base

| Característica | Valor |
|---|---|
| Registros originais | 100.000 |
| Registros após tratamento | 96.847 |
| Variáveis preditoras | 25 |
| Variável-alvo | Presença de doença cardíaca |
| Tipo do problema | Classificação binária |

A base utilizada é sintética e foi desenvolvida para fins acadêmicos, simulando características clínicas, demográficas e comportamentais associadas à ocorrência de doenças cardíacas.

---

## Metodologia

```mermaid
flowchart LR
 A["Análise exploratória"] --> B["Pré-processamento"]
 B --> C["Remoção de outliers"]
 C --> D["Codificação das variáveis"]
 D --> E["Árvore de Decisão"]
 D --> F["Random Forest"]
 D --> G["Regressão Logística"]
 E --> H["Avaliação"]
 F --> H
 G --> H
 H --> I["Comparação dos modelos"]
 I --> J["Interpretação dos resultados"]
```

**Pré-processamento:** verificação de dados ausentes e duplicados, remoção de outliers pelo método IQR, transformação das variáveis categóricas por One-Hot Encoding, padronização das variáveis numéricas e divisão dos dados em conjuntos de treino e teste.

**Modelos:** Árvore de Decisão, Random Forest e Regressão Logística.

**Avaliação:** acurácia, precisão, recall, F1-score, AUC-ROC e matriz de confusão.

**Otimização dos modelos:** seleção de hiperparâmetros por validação cruzada estratificada.

**Interpretação:** análise da importância das variáveis, comparação das curvas ROC e avaliação específica do papel do sono e do estresse na previsão de doença cardíaca.

---

## Estrutura do repositório

| Caminho | Conteúdo |
|---|---|
| `README.md` | Documentação principal do projeto |
| `relatorio_final.md` | Relatório científico completo |
| `codigo/` | Scripts de pré-processamento, modelagem e avaliação |
| `dados/` | Bases utilizadas no projeto |
| `imagens/` | Figuras, gráficos e visualizações |
| `resultados/` | Métricas e artefatos gerados pelos modelos |
| `docs/` | Materiais complementares e documentação das etapas |

---

## Como reproduzir

Instale o Python 3.11 ou superior.

Clone o repositório e instale as bibliotecas:

```bash
git clone https://github.com/Brunopb-ads/Fatores-associados-doenca-cardiaca.git
cd Fatores-associados-doenca-cardiaca
pip install -r requirements.txt
```

Execute os notebooks ou scripts disponíveis na pasta do projeto seguindo a sequência definida pela documentação.

---

## Tecnologias utilizadas

- Python 3
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-Learn
- Jupyter Notebook

---

## Limitações

Os modelos apresentam boa capacidade preditiva, porém os resultados devem ser interpretados com cautela.

- A base utilizada é sintética.
- Não houve validação externa com pacientes reais.
- O estudo identifica associações, não relações causais.
- Os modelos não devem ser utilizados para diagnóstico médico.
- Parte da capacidade preditiva observada pode estar associada à forma de construção da variável-alvo na base original.

---

## Referência da base

THALLA, Mohan Krishna.

**Heart Disease Prediction Dataset 2026**

Disponível em:

https://github.com/mohan13krishna/Heart-Disease-Prediction-Dataset-2026

---

## Equipe

Bruno Pereira Barros  
Millena Ribeiro de Amorim Honorato  
Laura Fellipeto Nani  
Arthur Pires Farnetti  
Wander Buzatti Sfredo Santos  

**Professor:** Gabriel Barbosa de Fonseca

Curso de Ciência de Dados, Unidade Praça da Liberdade – Instituto de Informática e Ciências Exatas, PUC Minas, Belo Horizonte – MG.

---

## Licença

Este projeto foi desenvolvido exclusivamente para fins acadêmicos na disciplina **Trabalho Interdisciplinar I – Sistemas Inteligentes** da **PUC Minas**.
