# Install required libraries (run once)
# !pip install pandas numpy matplotlib seaborn scikit-learn xgboost imbalanced-learn shap

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Load dataset directly from URL (Pima Indians Diabetes - UCI via GitHub mirror)
url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
columns = [
    'Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
    'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome'
]
df = pd.read_csv(url, names=columns)

print("Dataset shape:", df.shape)
print("\nFirst 5 rows:")
df.head()

# Basic info and class distribution
print("Dataset Info:")
print(df.info())
print("\nClass Distribution (0=No Diabetes, 1=Diabetes):")
print(df['Outcome'].value_counts())
print(f"\nClass balance: {df['Outcome'].value_counts(normalize=True).round(3).to_dict()}")

# Step 2.1: Handle Zero Values (Missing Data)
# In this dataset, 0s in medical columns = missing values
cols_with_zeros = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
print("Zero counts before imputation:")
print((df[cols_with_zeros] == 0).sum())

# Replace zeros with NaN
df[cols_with_zeros] = df[cols_with_zeros].replace(0, np.nan)

# Impute with median (robust to outliers)
for col in cols_with_zeros:
    df[col].fillna(df[col].median(), inplace=True)

print("\nMissing values after imputation:", df.isnull().sum().sum())

# Step 2.2: Statistical Summary
df.describe().round(2)

# Step 2.3: Exploratory Data Analysis (EDA)
fig, axes = plt.subplots(3, 3, figsize=(15, 12))
fig.suptitle('Feature Distributions by Diabetes Outcome', fontsize=16, fontweight='bold')

features = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
            'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']

for i, feature in enumerate(features):
    ax = axes[i // 3][i % 3]
    df[df['Outcome'] == 0][feature].hist(ax=ax, alpha=0.6, color='steelblue', label='No Diabetes', bins=20)
    df[df['Outcome'] == 1][feature].hist(ax=ax, alpha=0.6, color='coral', label='Diabetes', bins=20)
    ax.set_title(feature)
    ax.legend(fontsize=8)

axes[2][2].axis('off')  # Hide empty subplot
plt.tight_layout()
plt.savefig('feature_distributions.png', dpi=150, bbox_inches='tight')
plt.show()
print("Saved: feature_distributions.png")

# Correlation Heatmap
plt.figure(figsize=(10, 8))
corr_matrix = df.corr().round(2)
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, mask=mask, annot=True, cmap='coolwarm', fmt='.2f',
            linewidths=0.5, square=True)
plt.title('Feature Correlation Matrix', fontsize=14, pad=12)
plt.tight_layout()
plt.savefig('correlation_heatmap.png', dpi=150, bbox_inches='tight')
plt.show()
print("Saved: correlation_heatmap.png")

# Step 2.4: Feature/Target Split + Normalization
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

X = df.drop('Outcome', axis=1)
y = df['Outcome']

# Split: 80% train, 20% test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Standardize features (mean=0, std=1)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

print(f"Training set: {X_train.shape[0]} samples")
print(f"Test set:     {X_test.shape[0]} samples")
print(f"Features:     {list(X.columns)}")

# Step 2.5: Handle Class Imbalance with SMOTE
from imblearn.over_sampling import SMOTE

sm = SMOTE(random_state=42)
X_train_balanced, y_train_balanced = sm.fit_resample(X_train_scaled, y_train)

print("Before SMOTE:", dict(zip(*np.unique(y_train, return_counts=True))))
print("After  SMOTE:", dict(zip(*np.unique(y_train_balanced, return_counts=True))))

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    precision_score, recall_score, classification_report
)

# Define all models
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Random Forest':       RandomForestClassifier(n_estimators=100, random_state=42),
    'SVM':                 SVC(probability=True, random_state=42),
    
'Gradient Boosting':   GradientBoostingClassifier(n_estimators=100, random_state=42)
}

# Train and evaluate all models
results = {}
trained_models = {}

for name, model in models.items():
    model.fit(X_train_balanced, y_train_balanced)
    y_pred  = model.predict(X_test_scaled)
    y_proba = model.predict_proba(X_test_scaled)[:, 1]

    results[name] = {
        'Accuracy':  round(accuracy_score(y_test, y_pred) * 100, 2),
        'Precision': round(precision_score(y_test, y_pred) * 100, 2),
        'Recall':    round(recall_score(y_test, y_pred) * 100, 2),
        'F1-Score':  round(f1_score(y_test, y_pred) * 100, 2),
        'AUC-ROC':   round(roc_auc_score(y_test, y_proba) * 100, 2)
    }
    trained_models[name] = model

results_df = pd.DataFrame(results).T
print("Model Comparison (all values in %):")
results_df.sort_values('AUC-ROC', ascending=False)

# Visualize model comparison
fig, ax = plt.subplots(figsize=(12, 5))
results_df.plot(kind='bar', ax=ax, colormap='tab10', width=0.7)
ax.set_title('Model Comparison — All Metrics (%)', fontsize=14, pad=10)
ax.set_ylabel('Score (%)')
ax.set_ylim(50, 100)
ax.set_xticklabels(results_df.index, rotation=15, ha='right')
ax.legend(loc='lower right', frameon=True)
ax.axhline(y=80, color='gray', linestyle='--', alpha=0.4, label='80% threshold')
plt.tight_layout()
plt.savefig('model_comparison.png', dpi=150, bbox_inches='tight')
plt.show()
print("Saved: model_comparison.png")

from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay

# Use best model (XGBoost or Random Forest — typically highest AUC)
best_model_name = results_df['AUC-ROC'].idxmax()
best_model = trained_models[best_model_name]
print(f"Best model: {best_model_name}")

# Confusion Matrix
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

ConfusionMatrixDisplay.from_estimator(
    best_model, X_test_scaled, y_test,
    display_labels=['No Diabetes', 'Diabetes'],
    cmap='Blues', ax=axes[0]
)
axes[0].set_title(f'Confusion Matrix — {best_model_name}', fontsize=12)

# ROC Curve for all models
for name, model in trained_models.items():
    RocCurveDisplay.from_estimator(model, X_test_scaled, y_test,
                                   name=name, ax=axes[1])
axes[1].set_title('ROC Curves — All Models', fontsize=12)
axes[1].plot([0, 1], [0, 1], 'k--', alpha=0.3)

plt.tight_layout()
plt.savefig('evaluation_plots.png', dpi=150, bbox_inches='tight')
plt.show()
print("Saved: evaluation_plots.png")

# Feature Importance (Random Forest built-in)
rf_model = trained_models['Random Forest']
importances = pd.Series(rf_model.feature_importances_, index=X.columns)
importances_sorted = importances.sort_values(ascending=True)

plt.figure(figsize=(9, 5))
bars = plt.barh(importances_sorted.index, importances_sorted.values,
                color=plt.cm.RdYlGn(importances_sorted.values / importances_sorted.max()))
plt.xlabel('Feature Importance Score')
plt.title('Feature Importance — Random Forest', fontsize=13, pad=10)
plt.tight_layout()
plt.savefig('feature_importance.png', dpi=150, bbox_inches='tight')
plt.show()
print("Saved: feature_importance.png")

# SHAP Values — Explainable AI
import sys
import subprocess
try:
    import shap
except ImportError:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', 'shap'])
    import importlib
    importlib.invalidate_caches()
    import shap

xgb_model = trained_models['Gradient Boosting']
explainer = shap.TreeExplainer(xgb_model)
shap_values = explainer.shap_values(X_test_scaled)

plt.figure(figsize=(10, 6))
shap.summary_plot(
    shap_values, X_test_scaled,
    feature_names=X.columns.tolist(),
    plot_type='bar', show=False
)
plt.title('SHAP Feature Importance — XGBoost', fontsize=13, pad=10)
plt.tight_layout()
plt.savefig('shap_importance.png', dpi=150, bbox_inches='tight')
plt.show()
print("Saved: shap_importance.png")

# SHAP Beeswarm (shows direction of impact)
plt.figure(figsize=(10, 6))
shap.summary_plot(
    shap_values, X_test_scaled,
    feature_names=X.columns.tolist(), show=False
)
plt.title('SHAP Beeswarm — Feature Impact Direction', fontsize=13, pad=10)
plt.tight_layout()
plt.savefig('shap_beeswarm.png', dpi=150, bbox_inches='tight')
plt.show()
print("Saved: shap_beeswarm.png")

# Final Summary Table
print("=" * 65)
print("FINAL MODEL COMPARISON SUMMARY")
print("=" * 65)
print(results_df.sort_values('AUC-ROC', ascending=False).to_string())
print("=" * 65)
print(f"\nBest Model: {best_model_name}")
best = results_df.loc[best_model_name]
print(f"  Accuracy  : {best['Accuracy']}%")
print(f"  F1-Score  : {best['F1-Score']}%")
print(f"  AUC-ROC   : {best['AUC-ROC']}%")