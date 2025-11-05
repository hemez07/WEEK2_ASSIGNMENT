# 🏦 Credit Approval Prediction — Logistic Regression (Week 2)

A binary classification project to predict **credit application approval** using **Logistic Regression**.  
The project follows a full ML pipeline — from **data exploration** and **preprocessing** to **model training, interpretation**, and **evaluation** — built in **VS Code** with **scikit-learn**, **pandas**, and **matplotlib**.

---

## 🎯 Objective

Develop a logistic regression model to predict whether a credit application should be **approved (1)** or **denied (0)**.  
The model helps automate financial decision-making while remaining interpretable to stakeholders.

---

## 🧾 Dataset

- **Name:** UCI Credit Approval Dataset  
- **Source:** [Kaggle - UCI Credit Approval Data Set](https://www.kaggle.com/datasets/echo9k/uci-credit-approval-data-set)  
- **File:** `data/UCI_crx.csv`  
- **Size:** 690 records × 16 columns  
- **Target Column:** `A16` (`+` = approved, `-` = rejected)  
- **Missing Values:** Represented by `?`  

This dataset contains a mix of **numeric** and **categorical** variables that reflect applicant attributes such as income, employment, and credit history.

---

## 🧠 Model Overview

- **Algorithm:** Logistic Regression  
- **Library:** scikit-learn  
- **Pipeline Components:**
  - **Numeric:** Median imputation → StandardScaler  
  - **Categorical:** Most-frequent imputation → OneHotEncoder  
- **Class Weight:** `balanced` (to handle slight class imbalance)  
- **Solver:** `liblinear`  
- **Hyperparameters:** `C = 1.0`, `random_state = 42`

---

## ⚙️ Preprocessing Steps

| Step | Description |
|------|--------------|
| 1️⃣ | Replace `'?'` with `NaN` and convert numeric columns |
| 2️⃣ | Drop rows with missing target values |
| 3️⃣ | Impute numeric features (median) |
| 4️⃣ | Impute categorical features (most frequent) |
| 5️⃣ | Encode categoricals with OneHotEncoder |
| 6️⃣ | Scale numeric features with StandardScaler |
| 7️⃣ | Combine in a `ColumnTransformer` + `Pipeline` |

---

## 📊 Exploratory Data Analysis (EDA)

Six plots are automatically generated in the `figures/` folder:

| File | Description |
|-------|--------------|
| `hist_A2.png` | Histogram of numeric feature A2 |
| `hist_A3.png` | Histogram of numeric feature A3 |
| `boxplot_numerics.png` | Boxplots of numeric features (detect outliers) |
| `corr_heatmap.png` | Correlation heatmap for numeric variables |
| `countplot_A1.png` | Frequency of categories for A1 |
| `roc_curve.png` | ROC curve with AUC score |

---

## 📈 Model Performance

**Results (Threshold = 0.5)**  
- Accuracy: **0.87**  
- Precision (Class 1): **0.83**  
- Recall (Class 1): **0.89**  
- F1-Score: **0.86**  
- ROC-AUC: **0.96**

**Adjusted Threshold (0.35)** – optimized for higher recall  
- Accuracy: **0.89**  
- Recall (Class 1): **0.95**  
- Precision (Class 1): **0.83**

---

## 📂 Output Files

| File | Description |
|------|--------------|
| `outputs/coefficients_odds.csv` | Coefficients and odds ratios |
| `outputs/threshold_analysis.csv` | Precision/recall/F1 across thresholds |
| `outputs/metrics_summary.csv` | Summary of model performance |
| `outputs/logreg_pipeline.joblib` | Serialized scikit-learn pipeline |

---

## 🧮 Interpretation Example

| Feature | Coefficient | Odds Ratio | Interpretation |
|----------|--------------|-------------|----------------|
| `A9_t` | 1.54 | 4.67 | Category `A9 = t` increases odds of approval by ~4.7× |
| `A15` | 1.44 | 4.23 | A one-std increase in A15 multiplies odds by ~4.2× |
| `A6_x` | 1.41 | 4.09 | Category `A6 = x` boosts approval odds |
| `A13_p` | 1.03 | 2.81 | Category `A13 = p` roughly triples approval odds |

> 💡 Odds ratio > 1 → feature increases approval odds; < 1 → decreases odds.

---

## 🧰 Setup & Installation

### 1️⃣ Clone or unzip the project

```bash
git clone <your-repo-url>
cd credit-approval-logreg

2️⃣ Create and activate a virtual environment
Windows PowerShell
python -m venv .venv
.\.venv\Scripts\Activate

3️⃣ Install dependencies
pip install -r requirements.txt

4️⃣ Run the program
python src/main.py

🧩 Folder Structure
credit-approval-logreg/
├─ data/
│  └─ UCI_crx.csv
├─ src/
│  └─ main.py
├─ figures/
│  ├─ hist_A2.png
│  ├─ hist_A3.png
│  ├─ boxplot_numerics.png
│  ├─ corr_heatmap.png
│  ├─ countplot_A1.png
│  └─ roc_curve.png
├─ outputs/
│  ├─ coefficients_odds.csv
│  ├─ threshold_analysis.csv
│  ├─ metrics_summary.csv
│  └─ logreg_pipeline.joblib
├─ requirements.txt
├─ .gitignore
└─ README.md

🏁 Summary

✅ Logistic Regression model trained on real UCI dataset
✅ Full preprocessing (ColumnTransformer + Pipeline)
✅ 6 data visualization plots
✅ Model interpretation via coefficients → odds ratios
✅ Threshold analysis with ROC-AUC = 0.96
✅ Ready for presentation & GitHub submission