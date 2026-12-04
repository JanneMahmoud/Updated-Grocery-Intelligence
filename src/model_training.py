"""
model_training.py
-----------------
PySpark MLlib part of the ML workflow: splitting, preprocessing pipeline,
the three models, tuning, evaluation and saving.

Everything that learns from data (imputer, scaler, StringIndexer, OneHotEncoder
and the model) lives in ONE Spark Pipeline, so it is fitted on the training
data only and the exact same pipeline is re-used by the Streamlit app.
"""

import json
import os
import shutil
import tempfile
import time

import numpy as np
import pandas as pd
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.classification import (
    GBTClassificationModel, GBTClassifier,
    LogisticRegression, LogisticRegressionModel,
    RandomForestClassificationModel, RandomForestClassifier,
)
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import (
    Imputer, OneHotEncoder, StandardScaler, StringIndexer, VectorAssembler,
)
from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, StringType, StructField, StructType

RANDOM_STATE = 42


# ===========================================================================
# Input data preparation
# ===========================================================================
def cast_feature_types(df, numeric_features, categorical_features, label="label"):
    """Spark ML wants doubles for numbers, strings for categories and a double label."""
    out = df
    for col in numeric_features:
        out = out.withColumn(col, F.col(col).cast(DoubleType()))
    for col in categorical_features:
        out = out.withColumn(col, F.col(col).cast(StringType()))
    if label in out.columns:
        out = out.withColumn(label, F.col(label).cast(DoubleType()))
    return out


def add_class_weights(df, label="label"):
    """Add two weight columns: unweighted and balanced (like class_weight='balanced')."""
    counts = df.groupBy(label).count().toPandas().set_index(label)["count"]
    n_neg = float(counts.get(0.0, 0.0))
    n_pos = float(counts.get(1.0, 0.0))
    ratio = n_neg / n_pos if n_pos > 0 else 1.0
    return df.withColumn("weight_none", F.lit(1.0)).withColumn(
        "weight_balanced",
        F.when(F.col(label) == 1.0, F.lit(ratio)).otherwise(F.lit(1.0)))


# ===========================================================================
# Splitting (group-aware)
# ===========================================================================
def add_split_column(df, seed=RANDOM_STATE, train_pct=70, val_pct=15):
    """
    Put every customer into train / validation / test with a hash of user_id.
    Hashing keeps ALL rows of one customer in the same set (70% / 15% / 15%
    of customers), so the model is never tested on a customer it has seen.
    """
    bucket = F.pmod(F.xxhash64(F.col("user_id"), F.lit(seed)), F.lit(100))
    return df.withColumn("split",
                         F.when(bucket < train_pct, "train")
                          .when(bucket < train_pct + val_pct, "validation")
                          .otherwise("test"))


def split_by_customer(df, seed=RANDOM_STATE):
    """Return (train, validation, test) Spark DataFrames, split by customer."""
    df = add_split_column(df, seed)
    train = df.filter(F.col("split") == "train").drop("split")
    validation = df.filter(F.col("split") == "validation").drop("split")
    test = df.filter(F.col("split") == "test").drop("split")
    return train, validation, test


def subsample_customers(df, max_rows, seed=RANDOM_STATE):
    """Keep whole customers (used to keep the hyperparameter search fast)."""
    n_rows = df.count()
    fraction = min(1.0, max_rows / max(n_rows, 1))
    users = (df.select("user_id").distinct()
               .filter(F.rand(seed) < fraction)
               .select("user_id"))
    return df.join(users, "user_id", "left_semi")


# ===========================================================================
# Pipeline
# ===========================================================================
def build_preprocessor(numeric_features, categorical_features):
    """Impute -> (encode categories) -> assemble -> scale. Fitted on training data only."""
    stages = []
    if numeric_features:
        stages.append(Imputer(strategy="median",
                              inputCols=list(numeric_features),
                              outputCols=[f"{c}_imputed" for c in numeric_features]))
    if categorical_features:
        stages.append(StringIndexer(inputCols=list(categorical_features),
                                    outputCols=[f"{c}_index" for c in categorical_features],
                                    handleInvalid="keep"))  # unseen category -> extra bucket
        stages.append(OneHotEncoder(inputCols=[f"{c}_index" for c in categorical_features],
                                    outputCols=[f"{c}_oh" for c in categorical_features],
                                    handleInvalid="keep"))
    assembled = [f"{c}_imputed" for c in numeric_features] + \
                [f"{c}_oh" for c in categorical_features]
    stages.append(VectorAssembler(inputCols=assembled, outputCol="features_raw"))
    stages.append(StandardScaler(inputCol="features_raw", outputCol="features",
                                 withMean=True, withStd=True))
    return stages


def build_estimator(name, **params):
    """Create one of the three PySpark MLlib classifiers (params override the defaults)."""
    kwargs = {"featuresCol": "features", "labelCol": "label"}
    if name == "Logistic Regression":
        estimator, kwargs["maxIter"] = LogisticRegression, 100   # no seed for LR
    elif name == "Random Forest":
        estimator, kwargs["numTrees"], kwargs["seed"] = RandomForestClassifier, 100, RANDOM_STATE
    elif name == "Gradient Boosting":
        estimator, kwargs["maxIter"], kwargs["seed"] = GBTClassifier, 100, RANDOM_STATE
    else:
        raise ValueError(f"Unknown model: {name}")
    kwargs.update(params)          # tuned values replace the defaults
    return estimator(**kwargs)


def make_pipeline(estimator, numeric_features, categorical_features):
    """One Pipeline = preprocessing + model (the same object the app loads)."""
    return Pipeline(stages=build_preprocessor(numeric_features, categorical_features) + [estimator])


def default_models():
    """The three algorithms at their PySpark defaults (the baseline)."""
    return {name: build_estimator(name) for name in
            ["Logistic Regression", "Random Forest", "Gradient Boosting"]}


# Small search spaces, using PySpark parameter names.
SEARCH_SPACES = {
    "Logistic Regression": {
        "regParam": [100.0, 10.0, 1.0, 0.1],          # = 1 / C for C = 0.01, 0.1, 1, 10
        "weightCol": ["weight_none", "weight_balanced"],
    },
    # Depths above 12 and 400 GBT rounds take hours per fit in Spark on ~100k rows.
    "Random Forest": {
        "numTrees": [100, 200],
        "maxDepth": [8, 10, 12],
        "minInstancesPerNode": [20, 50, 100],
        "featureSubsetStrategy": ["sqrt", "0.5"],
        "weightCol": ["weight_none", "weight_balanced"],
    },
    # Recovery grid: 4 combinations with fixed class weights and subsampling,
    # so GBT tuning needs roughly 1/6 of the earlier search time.
    "Gradient Boosting": {
        "stepSize": [0.1],
        "maxIter": [100, 200],
        "maxDepth": [3, 5],
        "subsamplingRate": [0.8],
        "weightCol": ["weight_balanced"],
    },
}


def _random_combinations(search_space, n_iter, seed):
    """Pick up to n_iter different parameter combinations."""
    rng = np.random.RandomState(seed)
    keys = list(search_space)
    total = int(np.prod([len(search_space[k]) for k in keys]))
    combos, seen = [], set()
    while len(combos) < min(n_iter, total):
        combo = tuple((k, search_space[k][rng.randint(len(search_space[k]))]) for k in keys)
        if combo not in seen:
            seen.add(combo)
            combos.append(dict(combo))
    return combos


def _pr_auc(model, df):
    """Area under the precision-recall curve from a fitted Spark model."""
    evaluator = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="rawPrediction",
                                              metricName="areaUnderPR")
    return evaluator.evaluate(model.transform(df))


def _fold_column(seed, n_folds):
    return F.pmod(F.xxhash64(F.col("user_id"), F.lit(seed)), F.lit(n_folds))


def cross_val_pr_auc(pipeline, df, n_folds=3, seed=RANDOM_STATE):
    """
    Group-aware k-fold cross-validation on the tuning subset.
    Spark has no built-in grouped CV, so folds are made from a hash of user_id:
    every customer stays in exactly one fold.
    """
    df = df.withColumn("fold", _fold_column(seed, n_folds)).cache()
    scores = []
    for k in range(n_folds):
        fold_train = add_class_weights(df.filter(F.col("fold") != k))
        fold_valid = df.filter(F.col("fold") == k)
        model = pipeline.fit(fold_train)
        scores.append(_pr_auc(model, fold_valid))
    df.unpersist()
    return float(np.mean(scores))


def tune(name, search_space, numeric_features, categorical_features, df,
         n_iter=8, n_folds=3, seed=RANDOM_STATE):
    """
    Small randomised search scored by mean PR-AUC over 3 group-aware folds.
    Returns (best_params, best_score).
    """
    df = df.withColumn("fold", _fold_column(seed, n_folds)).cache()
    best_params, best_score = {}, -1.0
    for params in _random_combinations(search_space, n_iter, seed):
        pipeline = make_pipeline(build_estimator(name, **params),
                                 numeric_features, categorical_features)
        scores = []
        for k in range(n_folds):
            fold_train = add_class_weights(df.filter(F.col("fold") != k))
            fold_valid = df.filter(F.col("fold") == k)
            model = pipeline.fit(fold_train)
            scores.append(_pr_auc(model, fold_valid))
        score = float(np.mean(scores))
        if score > best_score:
            best_params, best_score = params, score
    df.unpersist()
    return best_params, best_score


# ===========================================================================
# Evaluation
# ===========================================================================
def add_score(pipeline_model, df):
    """Transform a DataFrame and add the positive-class score (0-1)."""
    out = pipeline_model.transform(df)
    return out.withColumn("score", vector_to_array(F.col("probability"))[1])


def score_counts(out, threshold):
    """True/False positives and negatives for one threshold (Spark does the counting)."""
    pred = out.withColumn("pred",
                          (F.col("score") >= F.lit(float(threshold))).cast("int"))
    counts = {(int(r["label"]), int(r["pred"])): r["count"]
              for r in pred.groupBy("label", "pred").count().collect()}
    tp = counts.get((1, 1), 0)
    fp = counts.get((0, 1), 0)
    fn = counts.get((1, 0), 0)
    tn = counts.get((0, 0), 0)
    return tp, fp, fn, tn


def best_f1_threshold(out):
    """Score cut-off with the highest F1 (chosen on validation data only)."""
    data = out.select("score", "label").toPandas()
    y = data["label"].to_numpy()
    scores = data["score"].to_numpy()
    best_threshold, best_f1 = 0.5, -1.0
    for threshold in np.arange(0.01, 1.00, 0.01):
        tp = np.sum((scores >= threshold) & (y == 1))
        fp = np.sum((scores >= threshold) & (y == 0))
        fn = np.sum((scores < threshold) & (y == 1))
        denominator = 2 * tp + fp + fn
        f1 = 2 * tp / denominator if denominator else 0.0
        if f1 > best_f1:
            best_threshold, best_f1 = float(threshold), f1
    return best_threshold


def classification_metrics(out, threshold):
    """Accuracy, precision, recall, F1, ROC-AUC and PR-AUC on one dataset."""
    tp, fp, fn, tn = score_counts(out, threshold)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    accuracy = (tp + tn) / max(tp + fp + fn + tn, 1)
    roc = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="rawPrediction",
                                        metricName="areaUnderROC").evaluate(out)
    pr = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="rawPrediction",
                                       metricName="areaUnderPR").evaluate(out)
    return {"accuracy": accuracy, "precision": precision, "recall": recall, "f1": f1,
            "roc_auc": roc, "pr_auc": pr, "threshold": float(threshold)}


def confusion(out, threshold):
    """2x2 confusion matrix in the usual order: [[TN, FP], [FN, TP]]."""
    tp, fp, fn, tn = score_counts(out, threshold)
    return np.array([[tn, fp], [fn, tp]])


def evaluate_on(pipeline_model, df, threshold=None):
    """Metrics on one dataset. If no threshold is given, the best-F1 one is used."""
    out = add_score(pipeline_model, df)
    if threshold is None:
        threshold = best_f1_threshold(out)
    return classification_metrics(out, threshold), out


def fit_timed(pipeline, df):
    """Fit a Spark Pipeline and return (fitted PipelineModel, seconds)."""
    start = time.time()
    model = pipeline.fit(df)
    return model, time.time() - start


def model_size_mb(pipeline_model):
    """Size of the saved Spark model directory (a simple complexity measure)."""
    tmp = tempfile.mkdtemp()
    path = os.path.join(tmp, "model")
    try:
        pipeline_model.write().overwrite().save(path)
        size = sum(os.path.getsize(os.path.join(root, name))
                   for root, _, files in os.walk(path) for name in files)
        return size / 1024 ** 2
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def checkpoint_exists(path):
    """True only when both the saved model directory and its JSON are present."""
    path = str(path)
    return os.path.isdir(path) and os.path.isfile(path + ".json")


def save_checkpoint(pipeline_model, path, metadata):
    """
    Save a fitted pipeline and its metadata so an interrupted run can resume.
    The model is first written to '<path>.tmp' and then renamed, so a crash
    during saving never leaves a half-written checkpoint behind.
    """
    path = str(path)
    tmp = path + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    pipeline_model.write().overwrite().save(tmp)
    shutil.rmtree(path, ignore_errors=True)
    os.replace(tmp, path)
    tmp_json = path + ".json.tmp"
    with open(tmp_json, "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2, default=str)
    os.replace(tmp_json, path + ".json")


def load_checkpoint(path):
    """Return (PipelineModel, metadata) if a complete checkpoint exists, else None."""
    if not checkpoint_exists(path):
        return None
    path = str(path)
    with open(path + ".json", "r", encoding="utf-8") as fh:
        metadata = json.load(fh)
    return PipelineModel.load(path), metadata


def describe_complexity(pipeline_model):
    """Short description of the fitted model size (used in the comparison table)."""
    model = pipeline_model.stages[-1]
    if isinstance(model, LogisticRegressionModel):
        return f"{model.coefficients.size} coefficients"
    if isinstance(model, RandomForestClassificationModel):
        nodes = sum(tree.numNodes for tree in model.trees)
        return f"{len(model.trees)} trees, {nodes:,} nodes"
    if isinstance(model, GBTClassificationModel):
        depth = max(tree.depth for tree in model.trees)
        return f"{len(model.trees)} boosting rounds, max depth {depth}"
    return type(model).__name__


def predict_scores(pipeline_model, pdf, numeric_features, categorical_features, spark):
    """
    Score a pandas DataFrame with the saved Spark pipeline.
    An explicit schema is used so all-missing batches keep numeric types.
    """
    features = list(numeric_features) + list(categorical_features)
    data = pdf[features].copy()
    for col in numeric_features:
        data[col] = pd.to_numeric(data[col], errors="coerce").astype(float)
    for col in categorical_features:
        data[col] = [None if v is None or (isinstance(v, float) and np.isnan(v)) else str(v)
                     for v in data[col]]
    schema = StructType([StructField(col, DoubleType()) for col in numeric_features] +
                        [StructField(col, StringType()) for col in categorical_features])
    sdf = spark.createDataFrame(data, schema=schema)
    return add_score(pipeline_model, sdf).select("score").toPandas()["score"].to_numpy()


def roc_curve_points(y_true, scores):
    """ROC points (fpr, tpr) computed with numpy from the Spark scores."""
    order = np.argsort(-np.asarray(scores))
    y = np.asarray(y_true)[order]
    true_positive = np.cumsum(y)
    false_positive = np.cumsum(1 - y)
    tpr = true_positive / max(true_positive[-1], 1)
    fpr = false_positive / max(false_positive[-1], 1)
    return np.r_[0.0, fpr], np.r_[0.0, tpr]


def pr_curve_points(y_true, scores):
    """Precision-recall points (recall, precision) computed with numpy."""
    order = np.argsort(-np.asarray(scores))
    y = np.asarray(y_true)[order]
    true_positive = np.cumsum(y)
    false_positive = np.cumsum(1 - y)
    precision = true_positive / np.maximum(true_positive + false_positive, 1)
    recall = true_positive / max(true_positive[-1], 1)
    return np.r_[recall, 0.0], np.r_[precision, 1.0]


def calibration_points(y_true, scores, n_bins=10):
    """Quantile calibration table + Brier score (computed with numpy)."""
    y_true = np.asarray(y_true, dtype=float)
    scores = np.asarray(scores, dtype=float)
    edges = np.quantile(scores, np.linspace(0, 1, n_bins + 1))
    bins = np.clip(np.digitize(scores, edges[1:-1]), 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        mask = bins == b
        if mask.any():
            rows.append({"mean_score": round(float(scores[mask].mean()), 4),
                         "observed_rate": round(float(y_true[mask].mean()), 4)})
    brier = float(np.mean((scores - y_true) ** 2))
    return pd.DataFrame(rows), brier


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
