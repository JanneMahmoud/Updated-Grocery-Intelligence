"""
explainability.py
-----------------
SHAP explanations for the final PySpark MLlib model (global and local).

PySpark MLlib has no built-in SHAP, so the saved Spark pipeline is explained
with SHAP's model-agnostic KernelExplainer. SHAP gives every feature a
contribution for one prediction:
  positive value -> pushes the model score UP   (more likely to be reordered)
  negative value -> pushes the model score DOWN

The 'department' column is one-hot encoded for the explainer (the same way the
old pipeline encoded it). To keep explanations readable we add those columns
back together into ONE 'department' contribution (SHAP values can be summed).
"""

import numpy as np
import pandas as pd
import shap
from pyspark.ml.feature import StringIndexerModel

from src import model_training as mt

FRIENDLY_NAMES = {
    "u_total_orders": "Customer's number of past orders",
    "u_avg_days_between": "Customer's average days between orders",
    "u_avg_basket_size": "Customer's average basket size",
    "u_reorder_ratio": "Customer's overall reorder habit",
    "u_distinct_products": "Different products the customer has bought",
    "p_purchases": "Product popularity (all customers)",
    "p_buyers": "Number of customers who buy the product",
    "p_reorder_rate": "Product's reorder rate (all customers)",
    "p_avg_cart_position": "Product's usual cart position",
    "aisle_reorder_rate": "Aisle's reorder rate",
    "up_times_bought": "Times this customer bought the product",
    "up_order_rate": "Share of the customer's orders with this product",
    "up_orders_since_last": "Orders since the customer last bought it",
    "up_rate_since_first": "Purchase rate since first buying it",
    "up_avg_cart_position": "Customer's usual cart position for it",
    "t_order_dow": "Day of the next order",
    "t_order_hour": "Hour of the next order",
    "t_days_since_prior": "Days since the previous order",
    "department": "Product department",
}


def friendly(name):
    return FRIENDLY_NAMES.get(name, name)


def category_labels(pipeline_model):
    """Map each categorical input column to the categories learned by StringIndexer."""
    mapping = {}
    for stage in pipeline_model.stages:
        if isinstance(stage, StringIndexerModel):
            input_cols = stage.getInputCols()
            if len(input_cols) == 1:                 # the project has one: department
                mapping[input_cols[0]] = list(stage.labels)
    return mapping


def encode_for_shap(X, numeric_features, categorical_features, mapping):
    """One-hot encode the category columns into a numeric matrix for KernelExplainer."""
    data = X.reset_index(drop=True)
    parts = [data[list(numeric_features)].astype(float)]
    names = list(numeric_features)
    for col in categorical_features:
        for label in mapping.get(col, []):
            colname = f"{col}_{label}"
            parts.append((data[col] == label).astype(float).rename(colname))
            names.append(colname)
    return pd.concat(parts, axis=1), names


def build_scorer(pipeline_model, numeric_features, categorical_features, spark):
    """
    Return three things:
      predict_raw     : pandas DataFrame with the original columns -> scores
      predict_encoded : numeric one-hot matrix (what KernelExplainer calls) -> scores
      mapping         : category labels learned by the pipeline
    """
    mapping = category_labels(pipeline_model)

    def predict_raw(pdf):
        return mt.predict_scores(pipeline_model, pdf, numeric_features, categorical_features, spark)

    shap_names = list(numeric_features)
    for col in categorical_features:
        shap_names += [f"{col}_{label}" for label in mapping.get(col, [])]

    def predict_encoded(matrix):
        encoded = pd.DataFrame(np.asarray(matrix, dtype=float), columns=shap_names)
        raw = encoded[list(numeric_features)].copy()
        for col in categorical_features:
            labels = mapping.get(col, [])
            cols = [f"{col}_{label}" for label in labels]
            block = encoded[cols].to_numpy() if cols else np.zeros((len(encoded), 0))
            if cols:
                idx = block.argmax(axis=1)
                is_set = block.sum(axis=1) > 0
                raw[col] = [labels[i] if is_set[j] else "__unknown__" for j, i in enumerate(idx)]
            else:
                raw[col] = "__unknown__"
        return predict_raw(raw[list(numeric_features) + list(categorical_features)])

    return predict_raw, predict_encoded, mapping


def make_explainer(predict_encoded, background_X, numeric_features, categorical_features, mapping):
    """Model-agnostic KernelExplainer around the Spark model (works for every model)."""
    background, _ = encode_for_shap(background_X, numeric_features, categorical_features, mapping)
    explainer = shap.KernelExplainer(predict_encoded, background.values, l1_reg=0)
    explainer._shap_columns = (numeric_features, categorical_features, mapping)
    return explainer


def shap_table(explainer, X, nsamples=200):
    """
    SHAP values for the POSITIVE class, one column per ORIGINAL feature
    (the one-hot department columns are summed into 'department').
    """
    numeric_features, categorical_features, mapping = explainer._shap_columns
    matrix, names = encode_for_shap(X, numeric_features, categorical_features, mapping)
    values = explainer.shap_values(matrix, nsamples=nsamples)
    if isinstance(values, list):          # some models return [class0, class1]
        values = values[1]
    values = np.asarray(values)
    if values.ndim == 3:                  # (rows, features, classes)
        values = values[:, :, 1]

    df = pd.DataFrame(values, columns=names, index=X.index)
    for col in categorical_features:
        cols = [c for c in df.columns if c.startswith(f"{col}_")]
        if cols:
            df[col] = df[cols].sum(axis=1)
            df = df.drop(columns=cols)
    return df


def base_value(explainer):
    value = np.asarray(explainer.expected_value).ravel()
    return float(value[-1])


def global_importance(shap_df):
    """Average absolute contribution of each feature (bigger = more influential)."""
    importance = shap_df.abs().mean().sort_values(ascending=False)
    return pd.DataFrame({"feature": importance.index,
                         "description": [friendly(f) for f in importance.index],
                         "mean_abs_shap": importance.values.round(4)})


def explain_row(shap_row, x_row):
    """Contributions for ONE prediction, largest effect first."""
    out = pd.DataFrame({
        "feature": shap_row.index,
        "description": [friendly(f) for f in shap_row.index],
        "value": [x_row[f] for f in shap_row.index],
        "contribution": shap_row.values,
    })
    return out.reindex(out["contribution"].abs().sort_values(ascending=False).index).reset_index(drop=True)


def format_value(value):
    if isinstance(value, (float, np.floating)):
        return f"{value:.2f}" if abs(value) < 10 else f"{value:,.0f}"
    if isinstance(value, (int, np.integer)):
        return f"{value:,}"
    return str(value)


def plain_language(explanation, top=3):
    """Turn the strongest contributions into short sentences."""
    sentences = []
    for _, r in explanation.head(top).iterrows():
        direction = "raises" if r["contribution"] > 0 else "lowers"
        sentences.append(f"{r['description']} = {format_value(r['value'])} → {direction} the score.")
    return sentences
