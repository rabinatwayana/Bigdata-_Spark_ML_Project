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

```
Bigdata_Distributed_ML_Project/
│
├── cluster/
│   └── (Cluster deployment configs / scripts)
│
├── cluster_output/
│   └── (Output artifacts generated on cluster runs)
│
├── data/
│   └── s3/                 # Reference / placeholder for S3 data paths
│
├── local/                  # Local test / sample data
│
├── .gitignore              # Files to ignore in Git
└── README.md               # Project documentation
```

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

### Results

To quantify the scalability characteristics of our pipeline, speedup factors relative to the 8-executor baseline configuration are computed and plotted as shown in Figure 3. For the 10% dataset, the speedup progressionachieved with 8 executors (1.00x baseline), 16 executors (2.05x), 24 executors (3.23x), and 30 executors (2.40x). The sub-linear speedup pattern is consistent with Amdahl's Law, which predicts that the achievable speedup is limited by the serial fraction of the computation. 

<img width="600" height="450" alt="image" src="https://github.com/user-attachments/assets/b2e351a1-a8fe-458d-ab73-f5e47a96f126" />


It demonstrates strong scaling up to 24 executors across all workloads, followed by significant performance degradation at 30 executors attributable to shared cluster resource contention. Furthermore, we examined weak scaling behavior by analyzing how execution time changed when both data volume and computational resources were increased proportionally. When data increased from 1% to 10% (10x growth) for 8 executors, execution time increased by a factor of 4.73 (from 5.5 to 26 minutes). This super-linear relationship indicates that data volume has a more significant impact on execution time than computational resources can compensate for, likely due to increased shuffle operations, memory pressure, and garbage collection overhead at larger data scales. From the experiment, it can be concluded that larger datasets benefit more from parallel processing.


