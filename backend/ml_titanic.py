from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

TRAIN_URL = "https://raw.githubusercontent.com/wesm/pydata-book/3rd-edition/datasets/titanic/train.csv"
TEST_URL = "https://raw.githubusercontent.com/wesm/pydata-book/3rd-edition/datasets/titanic/test.csv"
GENDER_MODEL_URL = "https://raw.githubusercontent.com/wesm/pydata-book/3rd-edition/datasets/titanic/genderclassmodel.csv"


def _build_preprocessor() -> ColumnTransformer:
    num_cols = ["Pclass", "Age", "SibSp", "Parch", "Fare"]
    cat_cols = ["Sex", "Embarked"]

    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ]
    )


def _get_candidates() -> Dict[str, Any]:
    return {
        "KNN": KNeighborsClassifier(n_neighbors=7),
        "LogisticRegression": LogisticRegression(max_iter=1000),
        "NaiveBayes": GaussianNB(),
        "DecisionTree": DecisionTreeClassifier(max_depth=5, random_state=42),
        "RandomForest": RandomForestClassifier(n_estimators=200, max_depth=7, random_state=42),
        "XGBoost": XGBClassifier(
            n_estimators=150,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="logloss",
            random_state=42,
        ),
    }


def evaluate_titanic_suite() -> Dict[str, Any]:
    train_df = pd.read_csv(TRAIN_URL)
    test_df = pd.read_csv(TEST_URL)
    gender_df = pd.read_csv(GENDER_MODEL_URL)

    features = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]
    X_train = train_df[features]
    y_train = train_df["Survived"].astype(int)
    X_test = test_df[features]

    target_col = "Survived" if "Survived" in gender_df.columns else gender_df.columns[-1]
    y_test_ref = gender_df[target_col].astype(int).values

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
    }

    comparison: List[Dict[str, Any]] = []
    fitted_pipes: Dict[str, Pipeline] = {}

    for name, clf in _get_candidates().items():
        pipe = Pipeline(steps=[("prep", _build_preprocessor()), ("clf", clf)])
        scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)

        row = {
            "model": name,
            "cv_recall": round(float(np.mean(scores["test_recall"])), 4),
            "cv_f1": round(float(np.mean(scores["test_f1"])), 4),
            "cv_auroc": round(float(np.mean(scores["test_roc_auc"])), 4),
            "cv_prauc": round(float(np.mean(scores["test_pr_auc"])), 4),
        }
        comparison.append(row)

        pipe.fit(X_train, y_train)
        fitted_pipes[name] = pipe

    best_row = max(comparison, key=lambda r: (r["cv_f1"] + r["cv_auroc"]))
    best_name = best_row["model"]
    best_pipe = fitted_pipes[best_name]

    test_pred = best_pipe.predict(X_test).astype(int)
    if hasattr(best_pipe, "predict_proba"):
        test_prob = best_pipe.predict_proba(X_test)[:, 1]
    else:
        test_prob = test_pred.astype(float)

    min_len = min(len(y_test_ref), len(test_pred))
    y_true_cmp = y_test_ref[:min_len]
    y_pred_cmp = test_pred[:min_len]
    y_prob_cmp = test_prob[:min_len]

    test_metrics = {
        "compared_against": "genderclassmodel.csv",
        "samples": int(min_len),
        "recall": round(float(recall_score(y_true_cmp, y_pred_cmp, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true_cmp, y_pred_cmp, zero_division=0)), 4),
        "auroc": round(float(roc_auc_score(y_true_cmp, y_prob_cmp)), 4),
        "prauc": round(float(average_precision_score(y_true_cmp, y_prob_cmp)), 4),
    }

    eda_summary = {
        "train_shape": list(train_df.shape),
        "test_shape": list(test_df.shape),
        "survival_rate_train": round(float(y_train.mean()), 4),
        "survival_rate_by_sex": {
            str(k): round(float(v), 4)
            for k, v in train_df.groupby("Sex")["Survived"].mean().items()
        },
        "survival_rate_by_pclass": {
            str(k): round(float(v), 4)
            for k, v in train_df.groupby("Pclass")["Survived"].mean().items()
        },
    }

    return {
        "eda": eda_summary,
        "model_comparison": comparison,
        "selected_model": best_name,
        "test_evaluation": test_metrics,
        "_best_pipeline": best_pipe,
    }


def predict_single_passenger(pipe: Pipeline, payload: Dict[str, Any]) -> Tuple[int, float]:
    df = pd.DataFrame([payload])
    pred = int(pipe.predict(df)[0])
    if hasattr(pipe, "predict_proba"):
        prob = float(pipe.predict_proba(df)[0][1])
    else:
        prob = float(pred)
    return pred, round(prob, 4)