#!/usr/bin/env python3
"""
================================================================================
Telecom Customer Churn Prediction Pipeline
================================================================================


Descripción: Pipeline end-to-end para predicción de churn en telecomunicaciones.
             Incluye EDA, feature engineering, entrenamiento de modelos,
             evaluación comparativa y explicabilidad con SHAP.
================================================================================
"""

# %% [markdown]
# # 1. Configuración e Importación de Librerías

# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Preprocessing
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

# Models
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

# Evaluation
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    roc_curve, precision_recall_curve, f1_score, accuracy_score,
    average_precision_score
)

# Imbalanced learning
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

# Explainability
import shap

# Serialization
import joblib

# Plot style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 11

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
FIG_DIR = BASE_DIR / "figures"
REPORTS_DIR = BASE_DIR / "reports"
SRC_DIR = BASE_DIR / "src"

FIG_DIR.mkdir(exist_ok=True)
REPORTS_DIR.mkdir(exist_ok=True)

print("✅ Librerías importadas correctamente")

# %% [markdown]
# # 2. Carga y Exploración Inicial de Datos

# %%
df = pd.read_csv(DATA_DIR / "telco_customer_churn.csv")

print(f"Dimensiones del dataset: {df.shape[0]} filas × {df.shape[1]} columnas")
print(f"\nColumnas:\n{list(df.columns)}")
print(f"\nTipos de datos:\n{df.dtypes.value_counts()}")
print(f"\nPrimeras filas:")
print(df.head())

# %%
# Resumen estadístico
print("\n📊 Resumen estadístico de variables numéricas:")
print(df.describe())

print(f"\n📊 Valores nulos por columna:")
print(df.isnull().sum())

print(f"\n📊 Distribución de la variable objetivo (Churn):")
print(df['Churn'].value_counts())
print(f"\nTasa de churn: {df['Churn'].value_counts(normalize=True)['Yes']*100:.1f}%")

# %% [markdown]
# # 3. Limpieza y Preprocesamiento de Datos

# %%
# Convertir TotalCharges a numérico (tiene espacios en blanco)
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
print(f"Valores nulos en TotalCharges tras conversión: {df['TotalCharges'].isnull().sum()}")

# Imputar con la mediana
df['TotalCharges'].fillna(df['TotalCharges'].median(), inplace=True)

# Convertir Churn a binario
df['Churn_binary'] = (df['Churn'] == 'Yes').astype(int)

# Eliminar customerID (no es feature)
df_clean = df.drop(columns=['customerID', 'Churn'])

print(f"✅ Dataset limpio: {df_clean.shape[0]} filas × {df_clean.shape[1]} columnas")

# %% [markdown]
# # 4. Análisis Exploratorio de Datos (EDA)

# %%
# 4.1 Distribución de la variable objetivo
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Countplot
churn_counts = df_clean['Churn_binary'].value_counts()
colors = ['#2ecc71', '#e74c3c']
axes[0].bar(['No Churn', 'Churn'], churn_counts.values, color=colors, edgecolor='white', linewidth=1.5)
axes[0].set_title('Distribución de Churn', fontsize=14, fontweight='bold')
axes[0].set_ylabel('Número de Clientes')
for i, v in enumerate(churn_counts.values):
    axes[0].text(i, v + 50, f'{v}\n({v/len(df_clean)*100:.1f}%)', ha='center', fontweight='bold')

# Pie chart
axes[1].pie(churn_counts.values, labels=['No Churn', 'Churn'], autopct='%1.1f%%',
            colors=colors, startangle=90, explode=(0, 0.05))
axes[1].set_title('Proporción de Churn', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig(FIG_DIR / "01_churn_distribution.png", dpi=150, bbox_inches='tight')
plt.close()
print("✅ Figura 01: Distribución de churn guardada")

# %%
# 4.2 Análisis de variables numéricas vs Churn
numeric_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for i, col in enumerate(numeric_cols):
    for label, color, name in [(0, '#2ecc71', 'No Churn'), (1, '#e74c3c', 'Churn')]:
        subset = df_clean[df_clean['Churn_binary'] == label][col]
        axes[i].hist(subset, bins=30, alpha=0.6, color=color, label=name, edgecolor='white')
    axes[i].set_title(f'Distribución de {col}', fontsize=13, fontweight='bold')
    axes[i].set_xlabel(col)
    axes[i].set_ylabel('Frecuencia')
    axes[i].legend()

plt.tight_layout()
plt.savefig(FIG_DIR / "02_numeric_distributions.png", dpi=150, bbox_inches='tight')
plt.close()
print("✅ Figura 02: Distribuciones numéricas guardada")

# %%
# 4.3 Tasa de churn por tipo de contrato
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

cat_features_eda = ['Contract', 'InternetService', 'PaymentMethod']
for i, col in enumerate(cat_features_eda):
    churn_rate = df.groupby(col)['Churn'].apply(lambda x: (x == 'Yes').mean() * 100)
    bars = axes[i].bar(churn_rate.index, churn_rate.values, color=sns.color_palette("husl", len(churn_rate)),
                       edgecolor='white', linewidth=1.5)
    axes[i].set_title(f'Tasa de Churn por {col}', fontsize=13, fontweight='bold')
    axes[i].set_ylabel('Tasa de Churn (%)')
    axes[i].tick_params(axis='x', rotation=30)
    for bar, val in zip(bars, churn_rate.values):
        axes[i].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                     f'{val:.1f}%', ha='center', fontweight='bold', fontsize=10)

plt.tight_layout()
plt.savefig(FIG_DIR / "03_churn_by_category.png", dpi=150, bbox_inches='tight')
plt.close()
print("✅ Figura 03: Churn por categoría guardada")

# %%
# 4.4 Matriz de correlación
numeric_df = df_clean.select_dtypes(include=[np.number])
corr_matrix = numeric_df.corr()

fig, ax = plt.subplots(figsize=(10, 8))
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r',
            center=0, square=True, linewidths=0.5, ax=ax)
ax.set_title('Matriz de Correlación', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(FIG_DIR / "04_correlation_matrix.png", dpi=150, bbox_inches='tight')
plt.close()
print("✅ Figura 04: Matriz de correlación guardada")

# %% [markdown]
# # 5. Feature Engineering

# %%
# Crear nuevas features
df_feat = df_clean.copy()

# Ratio de cargos mensuales sobre total
df_feat['ChargeRatio'] = df_feat['MonthlyCharges'] / (df_feat['TotalCharges'] + 1)

# Tenure en categorías
df_feat['TenureGroup'] = pd.cut(df_feat['tenure'],
                                 bins=[0, 12, 24, 48, 72],
                                 labels=['0-12m', '12-24m', '24-48m', '48-72m'])

# Número de servicios contratados
service_cols = ['PhoneService', 'MultipleLines', 'InternetService', 'OnlineSecurity',
                'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies']

def count_services(row):
    count = 0
    for col in service_cols:
        if row[col] not in ['No', 'No phone service', 'No internet service']:
            count += 1
    return count

df_feat['NumServices'] = df_feat.apply(count_services, axis=1)

# Cargos promedio por mes de tenure
df_feat['AvgChargePerMonth'] = df_feat['TotalCharges'] / (df_feat['tenure'] + 1)

print(f"✅ Features creadas. Nuevas dimensiones: {df_feat.shape}")
print(f"Nuevas columnas: ChargeRatio, TenureGroup, NumServices, AvgChargePerMonth")

# %% [markdown]
# # 6. Preparación de Datos para Modelamiento

# %%
# Separar features y target
target = 'Churn_binary'
drop_cols = [target, 'TenureGroup']  # TenureGroup tiene NaN por los bins

X = df_feat.drop(columns=drop_cols)
y = df_feat[target]

# Identificar columnas categóricas y numéricas
cat_cols = X.select_dtypes(include=['object']).columns.tolist()
num_cols = X.select_dtypes(include=[np.number]).columns.tolist()

print(f"Variables categóricas ({len(cat_cols)}): {cat_cols}")
print(f"Variables numéricas ({len(num_cols)}): {num_cols}")

# %%
# Preprocesador
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), num_cols),
        ('cat', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore'), cat_cols)
    ]
)

# Split train/test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\n📊 Split de datos:")
print(f"  Train: {X_train.shape[0]} muestras ({y_train.mean()*100:.1f}% churn)")
print(f"  Test:  {X_test.shape[0]} muestras ({y_test.mean()*100:.1f}% churn)")

# %% [markdown]
# # 7. Entrenamiento y Evaluación de Modelos

# %%
# Definir modelos
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=200, max_depth=5, random_state=42),
    'XGBoost': XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.1,
                              use_label_encoder=False, eval_metric='logloss', random_state=42),
    'LightGBM': LGBMClassifier(n_estimators=200, max_depth=5, learning_rate=0.1,
                                 random_state=42, verbose=-1)
}

# Entrenar y evaluar cada modelo con SMOTE
results = {}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for name, model in models.items():
    print(f"\n{'='*60}")
    print(f"🔧 Entrenando: {name}")
    print(f"{'='*60}")
    
    # Pipeline con SMOTE
    pipeline = ImbPipeline([
        ('preprocessor', preprocessor),
        ('smote', SMOTE(random_state=42)),
        ('classifier', model)
    ])
    
    # Cross-validation
    cv_scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring='roc_auc')
    
    # Fit final
    pipeline.fit(X_train, y_train)
    
    # Predict
    y_pred = pipeline.predict(X_test)
    y_pred_proba = pipeline.predict_proba(X_test)[:, 1]
    
    # Metrics
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_pred_proba)
    ap = average_precision_score(y_test, y_pred_proba)
    
    results[name] = {
        'pipeline': pipeline,
        'y_pred': y_pred,
        'y_pred_proba': y_pred_proba,
        'accuracy': acc,
        'f1_score': f1,
        'roc_auc': auc,
        'avg_precision': ap,
        'cv_auc_mean': cv_scores.mean(),
        'cv_auc_std': cv_scores.std()
    }
    
    print(f"  CV ROC-AUC: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
    print(f"  Test Accuracy: {acc:.4f}")
    print(f"  Test F1-Score: {f1:.4f}")
    print(f"  Test ROC-AUC: {auc:.4f}")
    print(f"  Test Avg Precision: {ap:.4f}")
    print(f"\n{classification_report(y_test, y_pred, target_names=['No Churn', 'Churn'])}")

# %% [markdown]
# # 8. Comparación de Modelos

# %%
# Tabla comparativa
comparison_df = pd.DataFrame({
    name: {
        'Accuracy': r['accuracy'],
        'F1-Score': r['f1_score'],
        'ROC-AUC': r['roc_auc'],
        'Avg Precision': r['avg_precision'],
        'CV AUC (mean)': r['cv_auc_mean'],
        'CV AUC (std)': r['cv_auc_std']
    }
    for name, r in results.items()
}).T

comparison_df = comparison_df.sort_values('ROC-AUC', ascending=False)
print("\n📊 Comparación de Modelos:")
print(comparison_df.round(4).to_string())

# Guardar tabla
comparison_df.round(4).to_csv(REPORTS_DIR / "model_comparison.csv")

# %%
# 8.1 Curvas ROC
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

colors_models = ['#3498db', '#2ecc71', '#e74c3c', '#f39c12', '#9b59b6']

for (name, r), color in zip(results.items(), colors_models):
    fpr, tpr, _ = roc_curve(y_test, r['y_pred_proba'])
    axes[0].plot(fpr, tpr, label=f"{name} (AUC={r['roc_auc']:.3f})", color=color, linewidth=2)

axes[0].plot([0, 1], [0, 1], 'k--', alpha=0.5, linewidth=1)
axes[0].set_xlabel('False Positive Rate', fontsize=12)
axes[0].set_ylabel('True Positive Rate', fontsize=12)
axes[0].set_title('Curvas ROC - Comparación de Modelos', fontsize=14, fontweight='bold')
axes[0].legend(loc='lower right', fontsize=9)
axes[0].grid(True, alpha=0.3)

# 8.2 Curvas Precision-Recall
for (name, r), color in zip(results.items(), colors_models):
    precision, recall, _ = precision_recall_curve(y_test, r['y_pred_proba'])
    axes[1].plot(recall, precision, label=f"{name} (AP={r['avg_precision']:.3f})", color=color, linewidth=2)

axes[1].set_xlabel('Recall', fontsize=12)
axes[1].set_ylabel('Precision', fontsize=12)
axes[1].set_title('Curvas Precision-Recall', fontsize=14, fontweight='bold')
axes[1].legend(loc='upper right', fontsize=9)
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(FIG_DIR / "05_roc_pr_curves.png", dpi=150, bbox_inches='tight')
plt.close()
print("✅ Figura 05: Curvas ROC y PR guardadas")

# %%
# 8.3 Barplot comparativo
fig, ax = plt.subplots(figsize=(12, 6))
metrics_to_plot = ['Accuracy', 'F1-Score', 'ROC-AUC', 'Avg Precision']
x = np.arange(len(comparison_df))
width = 0.2

for i, metric in enumerate(metrics_to_plot):
    bars = ax.bar(x + i * width, comparison_df[metric], width, label=metric, alpha=0.85)

ax.set_xlabel('Modelo', fontsize=12)
ax.set_ylabel('Score', fontsize=12)
ax.set_title('Comparación de Métricas por Modelo', fontsize=14, fontweight='bold')
ax.set_xticks(x + width * 1.5)
ax.set_xticklabels(comparison_df.index, rotation=15, ha='right')
ax.legend()
ax.set_ylim(0.5, 1.0)
ax.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig(FIG_DIR / "06_model_comparison_bars.png", dpi=150, bbox_inches='tight')
plt.close()
print("✅ Figura 06: Comparación de modelos guardada")

# %% [markdown]
# # 9. Análisis del Mejor Modelo

# %%
# Seleccionar el mejor modelo por ROC-AUC
best_model_name = comparison_df['ROC-AUC'].idxmax()
best_result = results[best_model_name]
best_pipeline = best_result['pipeline']

print(f"🏆 Mejor modelo: {best_model_name}")
print(f"   ROC-AUC: {best_result['roc_auc']:.4f}")
print(f"   F1-Score: {best_result['f1_score']:.4f}")

# %%
# 9.1 Matriz de confusión del mejor modelo
fig, ax = plt.subplots(figsize=(8, 6))
cm = confusion_matrix(y_test, best_result['y_pred'])
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
            xticklabels=['No Churn', 'Churn'], yticklabels=['No Churn', 'Churn'])
ax.set_xlabel('Predicción', fontsize=12)
ax.set_ylabel('Real', fontsize=12)
ax.set_title(f'Matriz de Confusión - {best_model_name}', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(FIG_DIR / "07_confusion_matrix_best.png", dpi=150, bbox_inches='tight')
plt.close()
print("✅ Figura 07: Matriz de confusión guardada")

# %% [markdown]
# # 10. Explicabilidad con SHAP

# %%
# Preparar datos para SHAP
X_test_processed = best_pipeline.named_steps['preprocessor'].transform(X_test)

# Obtener nombres de features después del preprocessing
cat_feature_names = best_pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(cat_cols)
feature_names = num_cols + list(cat_feature_names)

X_test_df = pd.DataFrame(X_test_processed, columns=feature_names)

# SHAP explainer
classifier = best_pipeline.named_steps['classifier']

# Usar TreeExplainer si es modelo de árboles, sino KernelExplainer
if hasattr(classifier, 'feature_importances_'):
    explainer = shap.TreeExplainer(classifier)
    shap_values = explainer.shap_values(X_test_df)
    
    # Para modelos binarios, shap_values puede ser lista
    if isinstance(shap_values, list):
        shap_values_plot = shap_values[1]
    else:
        shap_values_plot = shap_values
else:
    # Para Logistic Regression usar LinearExplainer
    explainer = shap.LinearExplainer(classifier, X_test_df)
    shap_values_plot = explainer.shap_values(X_test_df)

print(f"✅ SHAP values calculados para {best_model_name}")

# %%
# 10.1 SHAP Summary Plot (Bar)
fig, ax = plt.subplots(figsize=(12, 8))
shap.summary_plot(shap_values_plot, X_test_df, plot_type="bar", show=False, max_display=20)
plt.title(f'SHAP Feature Importance - {best_model_name}', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(FIG_DIR / "08_shap_importance_bar.png", dpi=150, bbox_inches='tight')
plt.close()
print("✅ Figura 08: SHAP importance bar guardada")

# %%
# 10.2 SHAP Summary Plot (Beeswarm)
fig, ax = plt.subplots(figsize=(12, 8))
shap.summary_plot(shap_values_plot, X_test_df, show=False, max_display=20)
plt.title(f'SHAP Summary - {best_model_name}', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(FIG_DIR / "09_shap_summary_beeswarm.png", dpi=150, bbox_inches='tight')
plt.close()
print("✅ Figura 09: SHAP beeswarm guardada")

# %% [markdown]
# # 11. Análisis de Negocio: Segmentos de Alto Riesgo

# %%
# Agregar probabilidades de churn al dataset de test
X_test_analysis = X_test.copy()
X_test_analysis['churn_probability'] = best_result['y_pred_proba']
X_test_analysis['churn_predicted'] = best_result['y_pred']
X_test_analysis['churn_actual'] = y_test.values

# Segmentos de alto riesgo (probabilidad > 0.7)
high_risk = X_test_analysis[X_test_analysis['churn_probability'] > 0.7]
print(f"\n🚨 Clientes de Alto Riesgo (prob > 0.7): {len(high_risk)} ({len(high_risk)/len(X_test_analysis)*100:.1f}%)")
print(f"\nCaracterísticas promedio de clientes de alto riesgo:")
print(f"  - Tenure promedio: {high_risk['tenure'].mean():.1f} meses")
print(f"  - Cargos mensuales promedio: ${high_risk['MonthlyCharges'].mean():.2f}")
print(f"  - Servicios promedio: {high_risk['NumServices'].mean():.1f}")

# %%
# 11.1 Distribución de probabilidades de churn
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Histograma de probabilidades
axes[0].hist(X_test_analysis[X_test_analysis['churn_actual']==0]['churn_probability'],
             bins=30, alpha=0.6, color='#2ecc71', label='No Churn', edgecolor='white')
axes[0].hist(X_test_analysis[X_test_analysis['churn_actual']==1]['churn_probability'],
             bins=30, alpha=0.6, color='#e74c3c', label='Churn', edgecolor='white')
axes[0].axvline(x=0.5, color='black', linestyle='--', linewidth=1.5, label='Umbral 0.5')
axes[0].set_xlabel('Probabilidad de Churn', fontsize=12)
axes[0].set_ylabel('Frecuencia', fontsize=12)
axes[0].set_title('Distribución de Probabilidades de Churn', fontsize=14, fontweight='bold')
axes[0].legend()

# Scatter: tenure vs MonthlyCharges coloreado por probabilidad
scatter = axes[1].scatter(X_test_analysis['tenure'], X_test_analysis['MonthlyCharges'],
                          c=X_test_analysis['churn_probability'], cmap='RdYlGn_r',
                          alpha=0.6, edgecolors='white', linewidth=0.5)
axes[1].set_xlabel('Tenure (meses)', fontsize=12)
axes[1].set_ylabel('Cargos Mensuales ($)', fontsize=12)
axes[1].set_title('Mapa de Riesgo de Churn', fontsize=14, fontweight='bold')
plt.colorbar(scatter, ax=axes[1], label='Probabilidad de Churn')

plt.tight_layout()
plt.savefig(FIG_DIR / "10_churn_risk_analysis.png", dpi=150, bbox_inches='tight')
plt.close()
print("✅ Figura 10: Análisis de riesgo de churn guardada")

# %% [markdown]
# # 12. Recomendaciones de Negocio

# %%
# Generar reporte de insights
insights = f"""
================================================================================
REPORTE DE INSIGHTS - PREDICCIÓN DE CHURN EN TELECOMUNICACIONES
================================================================================



1. RESUMEN EJECUTIVO
   - Se entrenaron 5 modelos de ML para predecir churn de clientes telecom
   - Mejor modelo: {best_model_name} (ROC-AUC: {best_result['roc_auc']:.4f})
   - Se identificaron {len(high_risk)} clientes de alto riesgo en el set de test

2. HALLAZGOS CLAVE
   - La tasa de churn en el dataset es ~26.5%
   - Los contratos mes a mes tienen la mayor tasa de churn (~42%)
   - Clientes con menor tenure tienen mayor probabilidad de churn
   - Los cargos mensuales altos están correlacionados con mayor churn
   - La falta de servicios de soporte técnico y seguridad online aumenta el riesgo

3. RECOMENDACIONES ACCIONABLES
   a) Programa de retención temprana: Focalizar en clientes con tenure < 12 meses
   b) Incentivos de contrato: Ofrecer beneficios por migrar a contratos anuales
   c) Bundles de servicios: Promover paquetes que incluyan seguridad y soporte
   d) Monitoreo proactivo: Implementar scoring mensual de riesgo de churn
   e) Intervención personalizada: Contactar clientes con probabilidad > 0.7

4. MÉTRICAS DE MODELO
"""

for name, r in sorted(results.items(), key=lambda x: x[1]['roc_auc'], reverse=True):
    insights += f"   {name:25s} | AUC: {r['roc_auc']:.4f} | F1: {r['f1_score']:.4f} | Acc: {r['accuracy']:.4f}\n"

insights += f"""
5. PRÓXIMOS PASOS
   - Implementar pipeline de scoring en producción
   - Configurar monitoreo de data drift y model drift
   - A/B testing de estrategias de retención basadas en el modelo
   - Reentrenamiento periódico con datos actualizados
================================================================================
"""

print(insights)

# Guardar reporte
with open(REPORTS_DIR / "business_insights.txt", 'w') as f:
    f.write(insights)

# %% [markdown]
# # 13. Guardar Modelo y Artefactos

# %%
# Guardar el mejor modelo
joblib.dump(best_pipeline, SRC_DIR / "best_churn_model.pkl")
print(f"✅ Modelo guardado: src/best_churn_model.pkl")

# Guardar el preprocessor info
model_info = {
    'model_name': best_model_name,
    'roc_auc': best_result['roc_auc'],
    'f1_score': best_result['f1_score'],
    'accuracy': best_result['accuracy'],
    'features': list(X.columns),
    'cat_features': cat_cols,
    'num_features': num_cols
}

joblib.dump(model_info, SRC_DIR / "model_info.pkl")
print(f"✅ Info del modelo guardada: src/model_info.pkl")

print("\n" + "="*60)
print("🎉 Pipeline completo ejecutado exitosamente!")
print("="*60)
