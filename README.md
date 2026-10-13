"""# Class 3 Student Performance Analysis & ML Pipeline

An end-to-end Machine Learning project analyzing, predicting, and classifying district-level learning outcomes of Class 3 students across India using the National Achievement Survey (NAS) dataset (2017 & 2021).

This project addresses both a **Regression** task (predicting exact average mathematical learning scores) and a **Multi-class Classification** task (categorizing districts into Low, Medium, and High performance tiers) based on English and language-literacy learning outcomes.

---

## 📊 Dataset & Scope
- **Target Population:** Class 3 students across **36 States/UTs** in India.
- **Data Size:** 1,404 districts surveyed across 2017 and 2021.
- **Input Features (17 total):** 
  - 10 English learning outcomes (`E302` to `E314`)
  - 2 regional language learning outcomes (`L304`, `L312`)
  - Geographic parameters (Encoded State and District values)
  - Metadata (Year, School counts, and Student survey population sample sizes)

---

## ⚙️ Pipeline Architecture

```
├── Phase 1: Data Enquiry
│   └── Data ingestion, structural audits, and categorical mapping.
├── Phase 2: Exploratory Data Analysis (EDA)
│   └── Outlier profiling, distribution skewness checks, spatial-temporal shifts, and correlation matrices.
├── Phase 3: Preprocessing & Engineering
│   └── Cleaning zero-variance columns, handling invalid records, median imputation, and feature scaling.
├── Phase 4: Regression Modeling
│   └── Continuous target modeling (`math_avg`) using 6 different models with 5-fold CV.
├── Phase 5: Classification Modeling
│   └── Multi-class tier categorization (Low, Medium, High) using 7 classifiers with 5-fold CV.
└── Phase 6: Core Insights & Reporting
    └── Synthesizing model architectures and key analytical findings.
```

---

## 📈 Key Findings & Insights
1. **The COVID-19 Impact (Temporal Shift):** 
   - National average Math performance decreased by **-7.10%** from 2017 to 2021.
   - English scores dropped less drastically by **-1.95%**.
2. **Language Drives Mathematics:**
   - High performance in regional languages (`L312`, correlation $r = 0.874$) and English reading comprehension (`E307`, correlation $r = 0.849$) serves as the strongest statistical predictor of mathematical competence in Class 3 students.
3. **Hardest Concept:** 
   - **`E313`** (English Reading/Pronunciation tasks) exhibited the lowest national mean score of **39.44%**.

---

## 🏆 Model Performance Summary

### 1. Regression (Target: `math_avg` score)
SVR with Radial Basis Function (RBF) kernel demonstrated outstanding predictive performance.

| Model | Test $R^2$ Score | RMSE | MAE | Status |
| :--- | :---: | :---: | :---: | :--- |
| **Support Vector Regressor (SVR)** | **0.941** | **2.18** | **1.67** | 🏆 **Best Model** |
| Gradient Boosting Regressor | 0.925 | 2.45 | 1.86 | High Accuracy |
| KNN Regressor | 0.919 | 2.55 | 1.95 | |
| Random Forest Regressor | 0.913 | 2.64 | 1.83 | |
| Linear Regression (Baseline) | 0.893 | 2.93 | 2.18 | |
| Decision Tree Regressor | 0.808 | 3.93 | 2.67 | |

### 2. Classification (Target: `performance_tier` [Low | Medium | High])
Classifying districts into performance tiers was handled exceptionally well by SVM classifier.

| Classifier Model | Test Accuracy | Status |
| :--- | :---: | :--- |
| **Support Vector Machine (SVM)** | **89.3%** | 🏆 **Best Model** |
| Random Forest Classifier | 85.8% | |
| KNN Classifier | 85.4% | |
| Naive Bayes Classifier | 85.4% | |
| Logistic Regression | 84.7% | |
| Gradient Boosting Classifier | 84.3% | |
| Decision Tree Classifier | 83.3% | |

---

## 🛠️ Installation & Reproduction
To replicate these outcomes, install the required numerical computing and visualization suite:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

Run the complete Python Jupyter Notebook file `Class_3_Performance_Pipeline.ipynb` to re-execute the cleaning steps, train the models, and regenerate the interactive figures.
"""

with open("README.md", "w", encoding="utf-8") as f:
    f.write(readme_content)

print("SUCCESS: README.md has been generated and saved locally.")
