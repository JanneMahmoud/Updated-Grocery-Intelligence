"""
model_training.py
-----------------
scikit-learn part of the ML workflow: splitting, preprocessing pipeline,
the three models, tuning, evaluation and saving.

Everything that learns from data (imputer, scaler, encoder, model) lives in ONE
sklearn Pipeline, so it is fitted on the training data only and the exact same
steps are re-used by the Streamlit app.
"""

import io
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score,
    precision_recall_curve, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42


# ===========================================================================
# Splitting
# ===========================================================================
def split_by_customer(df, test_size=0.15, val_size=0.15, seed=RANDOM_STATE):
    """
    70% / 15% / 15% split by CUSTOMER: all rows of one customer go to the same
    set. Otherwise the model could see a customer's other products in training
    and look better than it really is on new customers.
    """
    groups = df["user_id"]
    first = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_val_idx, test_idx = next(first.split(df, groups=groups))
    train_val, test = df.iloc[train_val_idx], df.iloc[test_idx]

    second = GroupShuffleSplit(n_splits=1, test_size=val_size / (1 - test_size), random_state=seed)
    train_idx, val_idx = next(second.split(train_val, groups=train_val["user_id"]))
    return (train_val.iloc[train_idx].reset_index(drop=True),
            train_val.iloc[val_idx].reset_index(drop=True),
            test.reset_index(drop=True))


def subsample_customers(df, max_rows, seed=RANDOM_STATE):
    """Smaller set of whole customers (used to keep hyperparameter search fast)."""
    users = df["user_id"].drop_duplicates().sample(frac=1, random_state=seed)
    rows_per_user = df.groupby("user_id").size().loc[users]
    keep = users[rows_per_user.cumsum().values <= max_rows]
    return df[df["user_id"].isin(keep)].reset_index(drop=True)


# ===========================================================================
# Pipeline
# ===========================================================================
def build_preprocessor(numeric_features, categorical_features):
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),   # safety net for missing values
        ("scale", StandardScaler()),                    # needed by Logistic Regression
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),  # unknown category -> all zeros
    ])
    return ColumnTransformer([
        ("num", numeric, numeric_features),
        ("cat", categorical, categorical_features),
    ])


def make_pipeline(model, numeric_features, categorical_features):
    return Pipeline([
        ("prep", build_preprocessor(numeric_features, categorical_features)),
        ("model", model),
    ])


# The three algorithms (all left at their defaults for the baseline)
def default_models():
    return {
        # Linear model: fast, easy to interpret, assumes a straight-line effect
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        # Many independent decision trees, averaged (bagging)
        "Random Forest": RandomForestClassifier(n_jobs=-1, random_state=RANDOM_STATE),
        # Trees built one after another, each fixing the previous errors (boosting).
        # HistGradientBoosting is scikit-learn's fast Gradient Boosting for large data.
        "Gradient Boosting": HistGradientBoostingClassifier(random_state=RANDOM_STATE),
    }


# Small, documented search spaces ("model__" = parameter of the model step)
SEARCH_SPACES = {
    "Logistic Regression": {
        "model__C": [0.01, 0.1, 1.0, 10.0],
        "model__class_weight": [None, "balanced"],
    },
    "Random Forest": {
        "model__n_estimators": [100, 200],
        "model__max_depth": [8, 12, 16, 20],
        "model__min_samples_leaf": [5, 20, 50],
        "model__max_features": ["sqrt", 0.5],
        "model__class_weight": [None, "balanced_subsample"],
    },
    "Gradient Boosting": {
        "model__learning_rate": [0.03, 0.05, 0.1, 0.2],
        "model__max_iter": [100, 200, 400],
        "model__max_leaf_nodes": [15, 31, 63],
        "model__min_samples_leaf": [20, 50, 100],
        "model__l2_regularization": [0.0, 0.1, 1.0],
        "model__class_weight": [None, "balanced"],
    },
}


def tune(pipeline, search_space, X, y, groups, n_iter, scoring="average_precision"):
    """
    Randomised search with 3-fold GroupKFold cross-validation (folds split by
    customer). Scoring = average precision (area under the precision-recall
    curve): it suits imbalanced data better than accuracy.
    """
    n_combos = int(np.prod([len(v) for v in search_space.values()]))
    search = RandomizedSearchCV(
        pipeline, search_space, n_iter=min(n_iter, n_combos), scoring=scoring,
        cv=GroupKFold(n_splits=3), random_state=RANDOM_STATE, n_jobs=1, refit=False,
    )
    search.fit(X, y, groups=groups)
    return search


# ===========================================================================
# Evaluation
# ===========================================================================
def positive_scores(pipeline, X):
    """Model score for the positive class (0-1). Not necessarily a calibrated probability."""
    return pipeline.predict_proba(X)[:, 1]


def best_f1_threshold(y_true, scores):
    """Pick the score cut-off that gives the highest F1 (chosen on VALIDATION data only)."""
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    best = int(np.argmax(f1[:-1]))     # the last point has no threshold
    return float(thresholds[best])


def classification_metrics(y_true, scores, threshold):
    y_pred = (scores >= threshold).astype(int)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, scores),
        "pr_auc": average_precision_score(y_true, scores),
        "threshold": threshold,
    }


def confusion(y_true, scores, threshold):
    return confusion_matrix(y_true, (scores >= threshold).astype(int))


def fit_timed(pipeline, X, y):
    start = time.time()
    pipeline.fit(X, y)
    return time.time() - start


def model_size_mb(pipeline):
    """Size of the fitted pipeline when saved - a simple, comparable complexity measure."""
    buffer = io.BytesIO()
    joblib.dump(pipeline, buffer)
    return buffer.tell() / 1024 ** 2


def describe_complexity(pipeline):
    model = pipeline.named_steps["model"]
    if isinstance(model, LogisticRegression):
        return f"{model.coef_.size} coefficients"
    if isinstance(model, RandomForestClassifier):
        nodes = sum(t.tree_.node_count for t in model.estimators_)
        return f"{len(model.estimators_)} trees, {nodes:,} nodes"
    if isinstance(model, HistGradientBoostingClassifier):
        return f"{model.n_iter_} boosting rounds, max {model.max_leaf_nodes} leaves/tree"
    return type(model).__name__


def evaluate_on(pipeline, X, y, threshold=None):
    """Metrics on one dataset. If no threshold is given, the best-F1 one is used."""
    scores = positive_scores(pipeline, X)
    if threshold is None:
        threshold = best_f1_threshold(y, scores)
    return classification_metrics(y, scores, threshold), scores


def error_breakdown(df, y_true, y_pred, column, bins=None):
    """Error rates by a feature (e.g. times bought) to see WHERE the model fails."""
    data = df[[column]].copy()
    if bins is not None:
        data[column] = pd.cut(data[column], bins=bins)
    data["actual"], data["predicted"] = y_true, y_pred
    data["false_negative"] = (data["actual"] == 1) & (data["predicted"] == 0)
    data["false_positive"] = (data["actual"] == 0) & (data["predicted"] == 1)
    out = data.groupby(column, observed=True).agg(
        rows=("actual", "size"),
        actual_positive_rate=("actual", "mean"),
        predicted_positive_rate=("predicted", "mean"),
        false_negatives=("false_negative", "sum"),
        false_positives=("false_positive", "sum"),
    ).reset_index()
    out[column] = out[column].astype(str)
    return out.round(3)
