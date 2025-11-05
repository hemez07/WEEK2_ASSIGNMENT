"""
src/main.py

Updated pipeline for Week 2 — Credit Approval (UCI_crx.csv)

- Drops rows with missing target (A16)
- Preprocessing via ColumnTransformer + Pipeline
- Trains Logistic Regression
- Exports coefficients -> odds ratios
- Performs threshold analysis
- Saves six plots to figures/
    1) hist_A2.png
    2) hist_A3.png
    3) boxplot_numerics.png
    4) corr_heatmap.png
    5) countplot_A1.png
    6) roc_curve.png

Run: python src/main.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix, classification_report,
    roc_auc_score, roc_curve,
    precision_score, recall_score, f1_score
)

# Reproducibility and directories
RANDOM_STATE = 42
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "UCI_crx.csv"
OUT_DIR = ROOT / "outputs"
FIG_DIR = ROOT / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

def load_and_clean(path: Path) -> pd.DataFrame:
    """
    Load UCI_crx.csv (no header) and clean:
    - set column names A1..A16
    - treat '?' as NaN
    - coerce numeric columns to numeric dtype
    - map target A16: '+'->1, '-'->0
    """
    df = pd.read_csv(path, header=None, na_values='?')
    df.columns = [
        'A1','A2','A3','A4','A5','A6','A7','A8',
        'A9','A10','A11','A12','A13','A14','A15','A16'
    ]

    # Replace explicit '?' if any remain
    df.replace('?', pd.NA, inplace=True)

    # Numeric columns as per UCI CRX description
    numeric_cols = ['A2','A3','A8','A11','A14','A15']
    for c in numeric_cols:
        df[c] = pd.to_numeric(df[c], errors='coerce')

    # Map target
    df['A16'] = df['A16'].map({'+': 1, '-': 0})

    return df

def plot_six_figures(df: pd.DataFrame, numeric_cols, categorical_cols):
    """
    Create and save six plots:
      1) hist for A2
      2) hist for A3
      3) boxplot for numeric columns
      4) correlation heatmap for numeric columns
      5) countplot for A1 (categorical)
      6) ROC curve will be drawn later after training (placeholder here)
    """
    # 1) Histogram A2
    plt.figure(figsize=(7,4))
    sns.histplot(df['A2'].dropna(), bins=30, kde=False)
    plt.title("Histogram — A2")
    plt.xlabel("A2")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "hist_A2.png")
    plt.show()
    plt.close()

    # 2) Histogram A3
    plt.figure(figsize=(7,4))
    sns.histplot(df['A3'].dropna(), bins=30, kde=False)
    plt.title("Histogram — A3")
    plt.xlabel("A3")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "hist_A3.png")
    plt.show()
    plt.close()

    # 3) Boxplot for numeric columns (show distribution & outliers)
    plt.figure(figsize=(10,6))
    sns.boxplot(data=df[numeric_cols], orient="h")
    plt.title("Boxplots — Numeric features")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "boxplot_numerics.png")
    plt.show()
    plt.close()

    # 4) Correlation heatmap
    plt.figure(figsize=(7,6))
    sns.heatmap(df[numeric_cols].corr(), annot=True, fmt=".2f", cmap="vlag")
    plt.title("Correlation heatmap — numerics")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "corr_heatmap.png")
    plt.show()
    plt.close()

    # 5) Countplot for a categorical column (A1)
    if 'A1' in categorical_cols:
        plt.figure(figsize=(6,4))
        sns.countplot(x='A1', data=df, order=df['A1'].value_counts().index)
        plt.title("Countplot — A1 (categorical)")
        plt.xlabel("A1")
        plt.tight_layout()
        plt.savefig(FIG_DIR / "countplot_A1.png")
        plt.show()
        plt.close()

def build_pipeline(numeric_features, categorical_features):
    # numeric pipeline
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
    ])

    # categorical pipeline
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
    ])

    preprocessor = ColumnTransformer(transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features),
    ])

    clf = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', LogisticRegression(
            solver='liblinear',
            class_weight='balanced',
            C=1.0,
            random_state=RANDOM_STATE
        ))
    ])

    return clf

def get_feature_names(preprocessor, numeric_features, categorical_features):
    """
    Return list of feature names after ColumnTransformer transform.
    """
    num_names = list(numeric_features)
    cat_transformer = preprocessor.named_transformers_['cat']
    try:
        ohe = cat_transformer.named_steps['onehot']
        cat_names = list(ohe.get_feature_names_out(categorical_features))
    except Exception:
        cat_names = []
    return num_names + cat_names

def plot_roc_curve(y_true, y_scores):
    roc_auc = roc_auc_score(y_true, y_scores)
    fpr, tpr, thr = roc_curve(y_true, y_scores)
    plt.figure(figsize=(6,5))
    plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
    plt.plot([0,1], [0,1], linestyle='--', color='grey')
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "roc_curve.png")
    plt.show()
    plt.close()
    return roc_auc

def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}. Place UCI_crx.csv in data/")

    # Load & clean
    df = load_and_clean(DATA_PATH)

    # Drop rows where target (A16) is missing
    n_before = df.shape[0]
    df = df.dropna(subset=['A16']).reset_index(drop=True)
    n_after = df.shape[0]
    print(f"Dropped {n_before - n_after} rows with missing target. New shape: {df.shape}")

    # Quick EDA prints
    print("Missing per column:\n", df.isna().sum())
    # Show class distribution
    class_counts = df['A16'].value_counts(dropna=False)
    class_props = df['A16'].value_counts(normalize=True, dropna=False)
    print("\nClass counts (A16):\n", class_counts.to_string())
    print("\nClass distribution (proportion):\n", class_props.to_string())

    # Define numeric and categorical features
    numeric_features = ['A2','A3','A8','A11','A14','A15']
    categorical_features = [c for c in df.columns if c not in numeric_features + ['A16']]

    # Save six exploratory plots (first five here; ROC will be generated after training)
    plot_six_figures(df, numeric_features, categorical_features)

    # Features and target
    X = df.drop(columns=['A16'])
    y = df['A16'].astype(int)

    # Train/test split (stratified)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    # Build pipeline and fit
    pipeline = build_pipeline(numeric_features, categorical_features)
    pipeline.fit(X_train, y_train)

    # Coefficients & odds ratios
    feature_names = get_feature_names(pipeline.named_steps['preprocessor'], numeric_features, categorical_features)
    coefs = pipeline.named_steps['classifier'].coef_.flatten()
    coef_df = pd.DataFrame({'feature': feature_names, 'coef': coefs})
    coef_df['odds_ratio'] = np.exp(coef_df['coef'])
    coef_df = coef_df.sort_values(by='odds_ratio', ascending=False)
    coef_df.to_csv(OUT_DIR / 'coefficients_odds.csv', index=False)
    print("\nTop coefficients & odds ratios:")
    print(coef_df.head(12).to_string(index=False))

    # Predictions & evaluation
    proba_test = pipeline.predict_proba(X_test)[:, 1]
    pred_05 = (proba_test >= 0.5).astype(int)

    # Confusion matrix & report
    print("\nConfusion matrix (threshold=0.5):")
    print(confusion_matrix(y_test, pred_05))
    print("\nClassification report (threshold=0.5):")
    print(classification_report(y_test, pred_05, zero_division=0))
    roc_auc = roc_auc_score(y_test, proba_test)
    print(f"\nROC AUC: {roc_auc:.4f}")

    # Save ROC curve (6th plot)
    plot_roc_curve(y_test, proba_test)

    # Threshold analysis (simple)
    thresholds_to_try = np.linspace(0.1, 0.9, 9)
    rows = []
    for t in thresholds_to_try:
        preds = (proba_test >= t).astype(int)
        precision = precision_score(y_test, preds, zero_division=0)
        recall = recall_score(y_test, preds, zero_division=0)
        f1 = f1_score(y_test, preds, zero_division=0)
        tn, fp, fn, tp = confusion_matrix(y_test, preds).ravel()
        rows.append({'threshold': t, 'precision': precision, 'recall': recall, 'f1': f1, 'tp': tp, 'fp': fp, 'tn': tn, 'fn': fn})
    th_df = pd.DataFrame(rows)
    th_df.to_csv(OUT_DIR / 'threshold_analysis.csv', index=False)
    print("\nThreshold analysis saved to outputs/threshold_analysis.csv")
    print(th_df.to_string(index=False))

    # Chosen threshold example (business decision)
    chosen_threshold = 0.35
    chosen_preds = (proba_test >= chosen_threshold).astype(int)
    print(f"\nMetrics at chosen threshold {chosen_threshold}:")
    print(classification_report(y_test, chosen_preds, zero_division=0))

    # Save model & metrics
    joblib.dump(pipeline, OUT_DIR / 'logreg_pipeline.joblib')
    metrics_summary = {
        'roc_auc': roc_auc,
        'precision_0.5': precision_score(y_test, pred_05, zero_division=0),
        'recall_0.5': recall_score(y_test, pred_05, zero_division=0),
    }
    pd.Series(metrics_summary).to_csv(OUT_DIR / 'metrics_summary.csv')
    print("\nSaved artifacts to outputs/ and figures/")

if __name__ == "__main__":
    main()
