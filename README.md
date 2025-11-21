## Big Data Machine Learning Pipeline with PySpark and AWS S3 for Land Cover Classification from FRACTAL Daatsets

This project implements an **end-to-end scalable Machine Learning pipeline** using **Apache Spark** and **AWS S3** for distributed data storage and processing.  
The goal is to efficiently handle **massive point cloud and LiDAR datasets "FRACTAL" ** by performing **data preprocessing, exploratory analysis, feature engineering, and model training** in a parallelized and memory-efficient way.

---

## Project Overview

The pipeline was developed as part of a collaborative Big Data and Machine Learning project.  
The dataset consists of **millions of 3D point cloud samples** stored as Parquet files in AWS S3, each containing information such as:

- 3D coordinates (x, y, z)
- LiDAR attributes (intensity, return number, number of returns, etc.)
- Classification labels (ground, vegetation, building, etc.)
- RGB and infrared values

Due to the large data volume, all operations are performed on **Spark clusters**.  
For local debugging and testing, the pipeline supports **sampling small subsets** of the data.

---

## Project Structure

├── data/
│ └──  sample_train.parquet # Local test data (small subset)

├── spark_ml.py # Main pipeline script

├── notebooks/
│ ├── eda_notebook.ipynb # Optional notebook for exploratory analysis
│ └── feature_analysis.ipynb

├── utils/
│ ├── data_loader.py # Handles S3 and local reads
│ ├── eda_utils.py # EDA and schema exploration tools
│ ├── ml_pipeline.py # Model training, evaluation, saving
│ └── visualization.py # Optional: plotting utilities

├── requirements.txt
├── README.md
└── .gitignore

---

## Workflow Overview

### 1. Data Loading
Data is read from:
- **AWS S3** using `s3a://` paths for full dataset processing, or
- **Local files** for debugging and EDA.

Example:
```bash
spark.read.parquet("s3a://bucket-name/train/*.parquet")
```

### 2. Data Exploration (EDA):
Performed using Spark DataFrame operations:
 - Schema inspection
 - Null/missing value counts
 - Numerical & categorical feature separation
 - Basic statistics (min, max, mean, std)
 - Class distribution and imbalance detection

Example:
```bash
df.describe().show()
df.groupBy("classification").count().show()
```

### 3. Data Preprocessing:
 - Convert all columns to proper data types
 - Handle missing or invalid entries
 - Encode categorical variables
 - Normalize numerical features
Example:
```bash
df = df.withColumn("intensity", col("intensity").cast("float"))
```


## 4. Feature Engineering:
 - Select relevant features for modeling
 - Optionally compute new derived features
 - Use VectorAssembler to combine predictors
Example:
```bash
assembler = VectorAssembler(
    inputCols=["x", "y", "z", "intensity", "red", "green", "blue"],
    outputCol="features"
)
```

## 5. Model Training:
Random Forest Classifier
Example:
```bash
from pyspark.ml.classification import RandomForestClassifier
rf = RandomForestClassifier(labelCol="label", featuresCol="features", numTrees=100)
model = rf.fit(train_data)
```

### TO BE UPDATED ................

