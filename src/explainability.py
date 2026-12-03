"""
explainability.py
-----------------
SHAP explanations for the final model (global and local).

SHAP gives every feature a contribution for one prediction:
  positive value -> pushes the model score UP   (more likely to be reordered)
  negative value -> pushes the model score DOWN
For tree models the contributions are in "log-odds" units of the score;
we only use their sign and size to explain, never as probabilities.

The 'department' column is one-hot encoded into many 0/1 columns by the
pipeline. To keep explanations readable we add those columns back together
into ONE 'department' contribution (SHAP values can be summed this way).
"""

import numpy as np
import pandas as pd
import shap
from sklearn.linear_model import LogisticRegression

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


def transform(pipeline, X):
    """Apply the fitted preprocessing step and return a dense array + clean names."""
    prep = pipeline.named_steps["prep"]
    Xt = prep.transform(X)
    if hasattr(Xt, "toarray"):
        Xt = Xt.toarray()
    names = [n.split("__", 1)[1] for n in prep.get_feature_names_out()]
    return Xt, names


def make_explainer(pipeline, background_X):
    """TreeExplainer for tree models, LinearExplainer for Logistic Regression."""
    model = pipeline.named_steps["model"]
    if isinstance(model, LogisticRegression):
        background, _ = transform(pipeline, background_X)
        return shap.LinearExplainer(model, background)
    return shap.TreeExplainer(model)


def shap_table(explainer, pipeline, X):
    """
    SHAP values for the POSITIVE class, one column per ORIGINAL feature
    (the one-hot department columns are summed into 'department').
    """
    Xt, names = transform(pipeline, X)
    values = explainer.shap_values(Xt)
    if isinstance(values, list):          # some models return [class0, class1]
        values = values[1]
    values = np.asarray(values)
    if values.ndim == 3:                  # (rows, features, classes)
        values = values[:, :, 1]

    df = pd.DataFrame(values, columns=names, index=X.index)
    dept_cols = [c for c in df.columns if c.startswith("department_")]
    df["department"] = df[dept_cols].sum(axis=1)
    return df.drop(columns=dept_cols)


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
