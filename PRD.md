# PRD — Sistema de Classificação de Vinho (Tinto × Branco)

**Projeto:** Avaliação A2 — Mineração de Dados (Grupo 5)  
**Instituição:** Universidade Estadual do Tocantins (UNITINS) — Curso de Sistemas de Informação  
**Professor:** Napoleão  
**Autores:** Daniel, Vladmir, Nedson e Paulo Henrique  
**Data:** 07 de dezembro de 2026  

---

## 1. Visão Geral do Produto

### 1.1 Problema
Em vinícolas e laboratórios de controle de qualidade, erros de rotulagem ou misturas indevidas entre lotes de vinho tinto e vinho branco podem ocorrer após a coleta e análise físico-química. A conferência manual a partir de laudos químicos exige tempo e conhecimento técnico especializado.

### 1.2 Solução Proposta
Um sistema completo de **classificação binária supervisionada** composto por:
1. **Pipeline de Mineração de Dados** (`A2_Grupo5_Classificacao_Vinho.ipynb`) que integra dois datasets públicos, realiza limpeza, análise exploratória, comparação de 6 algoritmos, ajuste de hiperparâmetros e exportação do melhor modelo no padrão **PMML 4.4**.
2. **Aplicação Web Conteinerizada** (`projeto/`) com API REST em **FastAPI** carregando o modelo PMML via `pypmml` e uma interface web responsiva para entrada de dados físico-químicos e classificação instantânea.

### 1.3 Objetivos e Métricas de Sucesso
| Objetivo | Métrica / Meta | Resultado Atual Observado |
| :--- | :--- | :--- |
| Alta capacidade de generalização com classes desbalanceadas | F1-score macro ≥ 0,95 na validação cruzada e no teste | **0,9933** (CV k=10) e **0,9942** (Teste) |
| Baixo erro de classificação em ambas as classes | Acurácia no conjunto de teste ≥ 0,95 | **0,9956** (1.596 amostras) |
| Interoperabilidade do modelo treinado | Exportação em formato aberto PMML 4.4 com 100% de concordância | **100,00%** de concordância (`modelo_classificacao_vinho.pmml`) |
| Disponibilização para uso prático | API funcional com resposta síncrona e interface web intuitiva | Implementado em FastAPI + HTML/JS + Docker |

---

## 2. Público-Alvo e Casos de Uso

### 2.1 Personas
* **Técnico de Laboratório / Controle de Qualidade:** Insere os 11 parâmetros do laudo físico-químico na interface web para confirmar se a amostra corresponde ao tipo declarado (`tinto` ou `branco`).
* **Avaliador / Pesquisador Acadêmico:** Reproduz o pipeline de mineração no notebook, analisa métricas, importância de atributos e regras de decisão.
* **Desenvolvedor / Integrador:** Consome o endpoint `POST /predict` da API REST para automatizar verificações em sistemas externos.

### 2.2 Casos de Uso Principais
* **UC01 — Classificar amostra via Interface Web:** O usuário preenche os 11 campos físico-químicos (ou usa os botões de exemplo de mediana para vinho tinto/branco), clica em *Classificar vinho* e visualiza o tipo previsto.
* **UC02 — Classificar amostra via API REST:** Um cliente HTTP envia um JSON válido para `POST /predict` e recebe a classe prevista (`tinto` ou `branco`) e o retorno bruto do modelo PMML.
* **UC03 — Monitoramento de Saúde do Serviço:** Um orquestrador consulta `GET /health` e recebe `{"status": "running"}`.

---

## 3. Escopo de Dados e Pipeline de Machine Learning

### 3.1 Origem e Integração dos Dados
* **Fonte:** UCI Machine Learning Repository — *Wine Quality* (Cortez et al., 2009; licença CC BY 4.0).
* **Arquivos originais:** `winequality-red.csv` (1.599 instâncias de vinho tinto) e `winequality-white.csv` (4.898 instâncias de vinho branco).
* **Dataset unificado (`vinhos_unificado.csv`):** 6.497 instâncias e 13 colunas padronizadas em português.
* **Limpeza:**
  * Valores ausentes: **0**.
  * Registros duplicados removidos antes da divisão treino/teste: **1.177**.
  * **Base final para modelagem:** **5.320 amostras únicas**, sendo **3.961 branco (74,5%)** e **1.359 tinto (25,5%)**.
  * Outliers (regra do IQR) foram mantidos por representarem medições laboratoriais reais.

### 3.2 Dicionário de Atributos (Contrato de Entrada)

| # | Atributo | Descrição | Unidade | Intervalo no Frontend | Validação na API (Pydantic) |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 1 | `acidez_fixa` | Ácidos não voláteis (tartárico) | g/dm³ | 3,8 a 15,9 | `>= 0` |
| 2 | `acidez_volatil` | Ácido acético | g/dm³ | 0,08 a 1,58 | `>= 0` |
| 3 | `acido_citrico` | Ácido cítrico | g/dm³ | 0 a 1,66 | `>= 0` |
| 4 | `acucar_residual` | Açúcar pós-fermentação | g/dm³ | 0,6 a 65,8 | `>= 0` |
| 5 | `cloretos` | Quantidade de sal | g/dm³ | 0,009 a 0,611 | `>= 0` |
| 6 | `so2_livre` | Dióxido de enxofre livre | mg/dm³ | 1 a 289 | `>= 0` |
| 7 | `so2_total` | Dióxido de enxofre total | mg/dm³ | 6 a 440 | `>= 0` |
| 8 | `densidade` | Densidade do vinho | g/cm³ | 0,98711 a 1,03898 | `> 0` |
| 9 | `ph` | Escala de acidez pH | 0 a 14 | 2,72 a 4,01 | `0 <= ph <= 14` |
| 10 | `sulfatos` | Sulfato de potássio | g/dm³ | 0,22 a 2,00 | `>= 0` |
| 11 | `alcool` | Teor alcoólico | % vol. | 8,0 a 14,9 | `0 <= alcool <= 100` |

> **Nota:** A coluna `qualidade` (0 a 10) existe no CSV apenas como atributo de controle exploratório e **não** é usada como preditora. O atributo-alvo é `tipo` (`tinto` ou `branco`).

### 3.3 Modelagem, Escolha do Modelo e Resultados
* **Divisão:** 70% treino (3.724 amostras) / 30% teste (1.596 amostras), estratificada.
* **Pré-processamento:** `StandardScaler` encapsulado em `Pipeline` (ajustado apenas no treino).
* **Comparação (Validação Cruzada Estratificada, k = 10):**
  1. **SVM:** Acurácia `0,9944` | F1 macro `0,9926`
  2. **Random Forest:** Acurácia `0,9936` | F1 macro `0,9915`
  3. **Regressão Logística:** Acurácia `0,9919` | F1 macro `0,9895`
  4. **KNN:** Acurácia `0,9917` | F1 macro `0,9891`
  5. **Árvore de Decisão:** Acurácia `0,9777` | F1 macro `0,9707`
  6. **Naive Bayes:** Acurácia `0,9740` | F1 macro `0,9661`
* **Ajuste de Hiperparâmetros (`GridSearchCV`) e Seleção:**
  * **SVM escolhido** (`C=1`, `gamma=0.1`, kernel RBF padrão do `SVC`, `class_weight="balanced"`): F1 macro (CV) = `0,9933`.
  * **Desempenho no Teste (1.596 amostras):** Acurácia `0,9956`, F1 macro `0,9942` (`branco`: F1 `0,9971`; `tinto`: F1 `0,9914`).
* **Interpretabilidade:** Os 3 atributos mais importantes segundo o Random Forest são `cloretos` (`0,3073`), `so2_total` (`0,2514`) e `acidez_volatil` (`0,1173`). Mesmo removendo esses 3 atributos, o Random Forest mantém acurácia de `0,9825` (F1 macro `0,9770`).

---

## 4. Requisitos Funcionais (RF)

* **RF01 — Carregamento de Modelo PMML:** O backend deve carregar `projeto/models/modelo_classificacao_vinho.pmml` na inicialização da aplicação usando `pypmml.Model.load`.
* **RF02 — Endpoint de Predição (`POST /predict`):** Receber os 11 atributos numéricos em formato JSON, validar tipos e limites via Pydantic (`VinhoFeatures`), ordenar as colunas exatamente conforme `ATRIBUTOS` e retornar:
  * `tipo_previsto`: `"tinto"` ou `"branco"`
  * `prediction_column`: nome da coluna de saída identificada no PMML
  * `raw_result`: dicionário bruto retornado pelo motor PMML
* **RF03 — Endpoint de Saúde (`GET /health`):** Retornar HTTP 200 com `{"status": "running"}`.
* **RF04 — Interface Web (`GET /`):** Servir `projeto/frontend/index.html` com formulário para os 11 atributos, destaque visual de campos inválidos, botões de preenchimento rápido (`Preencher exemplo de tinto` e `Preencher exemplo de branco` com as medianas do dataset) e exibição estilizada do resultado (`#8B1E3F` para tinto, `#E8D9A0` para branco).

---

## 5. Requisitos Não Funcionais (RNF) e Arquitetura

### 5.1 Stack Tecnológica
* **Ciência de Dados / Treinamento:** Python, `pandas`, `scikit-learn`, `matplotlib`, `seaborn`, `sklearn2pmml`.
* **Backend:** Python 3.11, `FastAPI`, `Uvicorn`, `Pydantic`, `pandas`, `pypmml`.
* **Runtime PMML:** Java Runtime Environment (`default-jre` no container) exigido pelo `pypmml`.
* **Frontend:** HTML5, CSS3 e JavaScript puro (sem dependências externas de build).
* **Empacotamento:** Docker (`python:3.11-slim` + `default-jre`, porta `8000`).

### 5.2 Estrutura do Repositório
```text
A2 meu grupo 5/
├── A2_Grupo5_Classificacao_Vinho.ipynb   # Pipeline completo de mineração e exportação PMML
├── Proposta_Dataset_A2_Grupo5_Vinho.pdf  # Proposta acadêmica formal do projeto
├── vinhos_unificado.csv                  # Dataset integrado (6.497 linhas)
└── projeto/
    ├── Dockerfile                        # Imagem Python 3.11 + JRE + Uvicorn
    ├── requirements.txt                  # Dependências da aplicação web
    ├── backend/
    │   ├── main.py                       # API FastAPI e integração PyPMML
    │   └── vinhos_unificado.csv          # Cópia do dataset unificado
    ├── frontend/
    │   └── index.html                    # Interface web de classificação
    └── models/
        └── modelo_classificacao_vinho.pmml # Modelo SVM + StandardScaler (PMML 4.4)
```

---

## 6. Riscos, Limitações e Melhorias Futuras

### 6.1 Riscos e Lacunas Identificados na Análise Técnica
1. **Diferença de validação entre Frontend e Backend:** O frontend restringe os inputs aos valores mínimo e máximo observados no dataset *Wine Quality* (ex.: `acidez_fixa` entre `3,8` e `15,9`), enquanto a API (`VinhoFeatures`) aceita valores mais amplos (`>= 0`). Amostras fora da faixa de treinamento (out-of-distribution) enviadas diretamente à API podem gerar predições menos confiáveis devido à padronização (`StandardScaler`) e ao kernel RBF.
2. **Ausência de probabilidade/confiança na resposta:** O modelo `SVC` foi exportado sem estimativa de probabilidade (`probability=False`), portanto a interface exibe apenas a classe final sem grau de confiança.
3. **Dependência de JRE para o `pypmml`:** A execução local fora do Docker falha caso o Java (JRE) não esteja instalado e acessível no `PATH`.
4. **Ausência de suíte de testes automatizados:** Não há testes unitários/integração para os endpoints `/health` e `/predict` nem validação automatizada de contrato do PMML no projeto web.
5. **Arquivo redundante no backend:** `projeto/backend/vinhos_unificado.csv` não é utilizado por `main.py`, aumentando desnecessariamente o contexto da imagem Docker (`COPY . .`).

### 6.2 Roadmap de Evolução Recomendado (Pós-Entrega A2)
* **Curto prazo:** Adicionar suíte de testes com `pytest` + `TestClient` (FastAPI) cobrindo `/health`, `/predict` (casos tinto, branco e erro 422) e remover a cópia não utilizada de `vinhos_unificado.csv` de `projeto/backend/` (ou adicioná-la ao `.dockerignore`).
* **Médio prazo:** Habilitar `probability=True` no `SVC` (ou exibir escore de decisão) para mostrar o nível de confiança na interface web e registrar logs estruturados de predições.
* **Longo prazo:** Adicionar predição em lote via upload de CSV na interface web para atender laudos laboratoriais múltiplos.
