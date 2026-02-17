# Telecom Customer Churn Prediction

[![Python](https://img.shields.io/badge/Python-3.11-blue.svg)](https://python.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-orange.svg)](https://scikit-learn.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## Descripción

Pipeline **end-to-end** para la predicción de abandono (*churn*) de clientes en una empresa de telecomunicaciones. El proyecto abarca desde el análisis exploratorio de datos (EDA) hasta la explicabilidad del modelo con SHAP, pasando por ingeniería de features, entrenamiento de múltiples algoritmos de Machine Learning y generación de recomendaciones de negocio accionables.

> **Contexto de negocio:** En la industria de telecomunicaciones, retener clientes existentes es significativamente más rentable que adquirir nuevos. Este proyecto construye un sistema de scoring que identifica clientes con alta probabilidad de abandono, permitiendo intervenciones proactivas de retención.

## Resultados Principales

| Modelo | ROC-AUC | F1-Score | Accuracy |
|--------|---------|----------|----------|
| Logistic Regression | **0.8477** | **0.6143** | 0.7353 |
| Random Forest | 0.8400 | 0.6163 | 0.7658 |
| LightGBM | 0.8319 | 0.5868 | 0.7771 |
| XGBoost | 0.8319 | 0.5802 | 0.7771 |
| Gradient Boosting | 0.8309 | 0.5794 | 0.7764 |

### Hallazgos Clave

- La **tasa de churn** en el dataset es ~26.5%
- Los **contratos mes a mes** presentan la mayor tasa de churn (~42%)
- Clientes con **tenure < 12 meses** tienen significativamente mayor probabilidad de abandono
- La ausencia de **soporte técnico** y **seguridad online** incrementa el riesgo de churn
- Se identificaron **359 clientes de alto riesgo** (probabilidad > 0.7) en el set de test

## Estructura del Proyecto

```
telecom-churn-prediction/
├── data/
│   └── telco_customer_churn.csv       # Dataset IBM Telco (7,043 clientes)
├── notebooks/
│   └── 01_churn_prediction_pipeline.py # Pipeline completo
├── src/
│   ├── best_churn_model.pkl           # Modelo serializado
│   └── model_info.pkl                 # Metadata del modelo
├── figures/
│   ├── 01_churn_distribution.png      # Distribución de churn
│   ├── 02_numeric_distributions.png   # Variables numéricas
│   ├── 03_churn_by_category.png       # Churn por categoría
│   ├── 04_correlation_matrix.png      # Matriz de correlación
│   ├── 05_roc_pr_curves.png           # Curvas ROC y PR
│   ├── 06_model_comparison_bars.png   # Comparación de modelos
│   ├── 07_confusion_matrix_best.png   # Matriz de confusión
│   ├── 08_shap_importance_bar.png     # SHAP importance
│   ├── 09_shap_summary_beeswarm.png   # SHAP beeswarm
│   └── 10_churn_risk_analysis.png     # Análisis de riesgo
├── reports/
│   ├── model_comparison.csv           # Tabla comparativa
│   └── business_insights.txt          # Reporte de insights
├── requirements.txt
├── LICENSE
└── README.md
```

## Visualizaciones

### Distribución de Churn
![Churn Distribution](figures/01_churn_distribution.png)

### Tasa de Churn por Categoría
![Churn by Category](figures/03_churn_by_category.png)

### Curvas ROC y Precision-Recall
![ROC PR Curves](figures/05_roc_pr_curves.png)

### Comparación de Modelos
![Model Comparison](figures/06_model_comparison_bars.png)

### SHAP Feature Importance
![SHAP Importance](figures/08_shap_importance_bar.png)

### Mapa de Riesgo de Churn
![Risk Analysis](figures/10_churn_risk_analysis.png)

## Metodología

1. **Análisis Exploratorio (EDA):** Exploración de distribuciones, correlaciones y patrones de churn por segmentos.
2. **Feature Engineering:** Creación de variables derivadas (ChargeRatio, NumServices, AvgChargePerMonth, TenureGroup).
3. **Preprocesamiento:** Estandarización numérica, One-Hot Encoding categórico, manejo de desbalance con SMOTE.
4. **Modelamiento:** Entrenamiento de 5 algoritmos con validación cruzada estratificada (5-fold).
5. **Evaluación:** Comparación mediante ROC-AUC, F1-Score, Precision-Recall y matrices de confusión.
6. **Explicabilidad:** Análisis SHAP para interpretabilidad global y local del modelo.
7. **Insights de Negocio:** Identificación de segmentos de riesgo y recomendaciones accionables.

## Tecnologías Utilizadas

- **Python 3.11** — Lenguaje principal
- **pandas / NumPy** — Manipulación y análisis de datos
- **scikit-learn** — Preprocesamiento y modelos base
- **XGBoost / LightGBM** — Gradient boosting avanzado
- **imbalanced-learn** — Manejo de clases desbalanceadas (SMOTE)
- **SHAP** — Explicabilidad de modelos
- **matplotlib / seaborn** — Visualización de datos

## Instalación y Uso

```bash
# Clonar repositorio
git clone https://github.com/<tu-usuario>/telecom-churn-prediction.git
cd telecom-churn-prediction

# Instalar dependencias
pip install -r requirements.txt

# Ejecutar pipeline completo
python notebooks/01_churn_prediction_pipeline.py
```

## Dataset

Se utiliza el dataset **IBM Telco Customer Churn**, que contiene información de 7,043 clientes de una empresa de telecomunicaciones en California, incluyendo datos demográficos, servicios contratados, información de facturación y si el cliente abandonó el servicio.

- **Fuente:** [IBM Sample Data Sets](https://github.com/IBM/telco-customer-churn-on-icp4d)
- **Registros:** 7,043 clientes
- **Features:** 21 variables (demográficas, servicios, facturación)
- **Target:** Churn (Yes/No)

## Recomendaciones de Negocio

1. **Programa de retención temprana:** Focalizar en clientes con tenure < 12 meses
2. **Incentivos de contrato:** Ofrecer beneficios por migrar a contratos anuales
3. **Bundles de servicios:** Promover paquetes que incluyan seguridad y soporte técnico
4. **Monitoreo proactivo:** Implementar scoring mensual de riesgo de churn
5. **Intervención personalizada:** Contactar clientes con probabilidad > 0.7

## Licencia

Este proyecto está bajo la Licencia MIT. Ver [LICENSE](LICENSE) para más detalles.
