# 🏥 Healthcare Predictive Analytics — Disease Detection

> **Data Analytics Internship Project** | Predicting Diabetes Risk using Machine Learning & Explainable AI

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-orange?logo=scikit-learn)
![SHAP](https://img.shields.io/badge/SHAP-Explainable_AI-purple)
![Dataset](https://img.shields.io/badge/Dataset-UCI%20Pima%20Diabetes-lightgrey)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 📌 Project Overview

This project builds an end-to-end **machine learning pipeline** to predict the risk of diabetes using the **Pima Indians Diabetes Dataset** (UCI / Kaggle). It covers the complete data analytics lifecycle — from raw data cleaning to explainable AI — and demonstrates responsible, ethical handling of sensitive medical records.

---

## 🎯 Objectives

- Predict whether a patient is at risk of diabetes (binary classification)
- Clean and normalize raw medical records (handle missing values encoded as zeros)
- Balance the imbalanced dataset using **SMOTE**
- Compare 4 classification models using AUC-ROC as the primary metric
- Explain model predictions using **SHAP** (Explainable AI)
- Follow ethical data handling and patient privacy principles

---

## 📁 Project Structure

```
healthcare-predictive-analytics/
│
├── healthcare_predictive_analytics.py   ← Main pipeline (single file, fully runnable)
│
├── outputs/                             ← Auto-generated charts (after running)
│   ├── feature_distributions.png
│   ├── correlation_heatmap.png
│   ├── model_comparison.png
│   ├── evaluation_plots.png
│   ├── feature_importance.png
│   ├── shap_importance.png
│   └── shap_beeswarm.png
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 📊 Dataset

**Pima Indians Diabetes Dataset** — UCI Machine Learning Repository

| Feature | Description |
|---|---|
| Pregnancies | Number of times pregnant |
| Glucose | Plasma glucose concentration (2-hr oral glucose tolerance test) |
| BloodPressure | Diastolic blood pressure (mm Hg) |
| SkinThickness | Triceps skin fold thickness (mm) |
| Insulin | 2-hour serum insulin (mu U/ml) |
| BMI | Body mass index (weight kg / height m²) |
| DiabetesPedigreeFunction | Family history diabetes likelihood score |
| Age | Age in years |
| **Outcome** | **Target: 1 = Diabetic, 0 = Not diabetic** |

- **768 patients**, **8 features**, **35% positive (diabetic) class**
- Dataset loads automatically from URL — no manual download needed

---

## ⚙️ Setup & Installation

```bash
# 1. Clone this repository
git clone https://github.com/YOUR_USERNAME/healthcare-predictive-analytics.git
cd healthcare-predictive-analytics

# 2. (Optional) Create a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## 🚀 How to Run

```bash
python healthcare_predictive_analytics.py
```

That's it — the script downloads the dataset, runs the full pipeline, and saves all 7 charts automatically.

---

## 🤖 Models Compared

| Model | Accuracy | Precision | Recall | F1-Score | AUC-ROC |
|---|---|---|---|---|---|
| **Gradient Boosting** ⭐ | **76.62%** | **64.06%** | **75.93%** | **69.49%** | **82.13%** |
| Random Forest | 75.32% | 62.90% | 72.22% | 67.24% | 81.42% |
| SVM | 72.73% | 59.68% | 68.52% | 63.79% | 81.14% |
| Logistic Regression | 71.43% | 58.06% | 66.67% | 62.07% | 81.15% |

---

## 📈 Pipeline Steps

1. **Data Loading** — Loads directly from UCI GitHub mirror URL
2. **Missing Value Handling** — Replaces biologically invalid zeros with column medians
3. **EDA** — Distribution plots + correlation heatmap
4. **Train/Test Split** — 80/20 stratified split
5. **Normalization** — StandardScaler (mean=0, std=1)
6. **SMOTE** — Synthetic oversampling to fix class imbalance
7. **Model Training** — 4 classifiers trained and evaluated
8. **Feature Importance** — Random Forest built-in importance scores
9. **SHAP Explainability** — TreeExplainer bar plot + beeswarm plot

---

## 🔒 Ethical Considerations & Data Privacy

This project follows responsible data practices for healthcare ML:

| Principle | Implementation |
|---|---|
| **Anonymized Data** | Uses publicly available, de-identified UCI dataset — no real patient identifiers |
| **Bias Transparency** | Dataset represents Pima Indian women aged 21+; results should not be generalized to all populations |
| **No Data Dropping** | Zero-values imputed with median instead of dropped to avoid selection bias |
| **Explainability** | SHAP plots ensure predictions can be understood and challenged by clinicians |
| **Recall Priority** | In disease detection, minimizing false negatives (missed cases) is critical — Recall metric is highlighted |
| **Research Use Only** | This tool is for educational purposes; any clinical deployment would require regulatory approval and physician oversight |

---

## 📦 Requirements

```
pandas>=1.5
numpy>=1.23
scikit-learn>=1.2
matplotlib>=3.6
seaborn>=0.12
imbalanced-learn>=0.11
shap>=0.42
```

---

## 👤 Author

**[Your Name]**
Data Analytics Intern
[LinkedIn](https://linkedin.com/in/yourprofile) | [GitHub](https://github.com/yourusername)

---

## 📄 License

MIT License — free to use for learning and research.

---

## 🙏 Acknowledgements

- [UCI Machine Learning Repository](https://archive.ics.uci.edu/) — Pima Indians Diabetes Dataset
- [Jason Brownlee / Machine Learning Mastery](https://github.com/jbrownlee/Datasets) — Dataset mirror
- Scikit-learn, SHAP, and imbalanced-learn open-source communities
