
"""
config.py
---------
One place for project paths and the Spark session.
"""

import os
import sys
import shutil
from pathlib import Path

# ---------------------------------------------------------------------------
# 1. Project paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
TABLES_DIR = OUTPUTS_DIR / "tables"
FIGURES_DIR = OUTPUTS_DIR / "figures"
MODELS_DIR = PROJECT_ROOT / "models"

RAW_FILES = {
    "aisles": RAW_DIR / "aisles.csv",
    "departments": RAW_DIR / "departments.csv",
    "products": RAW_DIR / "products.csv",
    "orders": RAW_DIR / "orders.csv",
    "order_products_prior": RAW_DIR / "order_products__prior.csv",
    "order_products_train": RAW_DIR / "order_products__train.csv",
}

for folder in [PROCESSED_DIR, TABLES_DIR, FIGURES_DIR, MODELS_DIR]:
    folder.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Brand + chart colours
# ---------------------------------------------------------------------------
BRAND = {
    "soft_black": "#20201E",
    "surface": "#262622",
    "cream": "#F4EBD5",
    "brass": "#A88A52",
    "olive": "#879477",
    "muted": "#A49C8A",
}

SERIES = ["#B8892D", "#337AB0", "#68A859", "#9C5EAA", "#AD472E"]
OTHER_GREY = "#6B675E"
SEQUENTIAL = ["#2E2B24", "#5A4A2C", "#8A6E35", "#B8892D", "#E3C27A", "#F4EBD5"]


# ---------------------------------------------------------------------------
# 2. Spark settings
# ---------------------------------------------------------------------------
SPARK_DRIVER_MEMORY = os.environ.get("SPARK_DRIVER_MEMORY", "1g")
SHUFFLE_PARTITIONS = 8


# ---------------------------------------------------------------------------
# 3. Java setup
# ---------------------------------------------------------------------------
def ensure_java():
    """Use existing Java or install Java 17 when running in the cloud."""

    java_home = os.environ.get("JAVA_HOME")

    if java_home:
        java_path = Path(java_home) / "bin" / (
            "java.exe" if os.name == "nt" else "java"
        )
    else:
        java_path = None

    if java_path is None or not java_path.exists():
        existing_java = shutil.which("java")

        if existing_java:
            java_home = str(Path(existing_java).resolve().parent.parent)
        else:
            import jdk

            print("Java not found. Installing Java 17...")
            java_home = jdk.install("17", jre=True)
            print(f"Java 17 installed at: {java_home}")

    os.environ["JAVA_HOME"] = str(java_home)
    java_bin = str(Path(java_home) / "bin")

    os.environ["PATH"] = java_bin + os.pathsep + os.environ.get("PATH", "")


# ---------------------------------------------------------------------------
# 4. Spark session
# ---------------------------------------------------------------------------
def get_spark(app_name="GroceryIntelligence"):
    """Create or reuse a local Spark session configured for this project."""

    # Java must be ready before importing PySpark.
    ensure_java()

    from pyspark.sql import SparkSession

    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

    spark = (
        SparkSession.builder
        .appName(app_name)
        .master("local[2]")
        .config("spark.driver.memory", SPARK_DRIVER_MEMORY)
        .config("spark.driver.maxResultSize", "512m")
        .config("spark.sql.shuffle.partitions", SHUFFLE_PARTITIONS)
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .config("spark.ui.showConsoleProgress", "true")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("ERROR")
    return spark
