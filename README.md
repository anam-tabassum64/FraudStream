# FraudStream – Distributed Financial Fraud Detection & Network Analytics

A Big Data and Machine Learning project for detecting fraudulent financial transactions using Apache Spark, PySpark MLlib, Scala GraphX, and Streamlit.

---

## 1. Project Overview

**FraudStream** is a distributed financial fraud detection and analytics system designed to identify suspicious financial transactions from large-scale transaction datasets.

The project uses Apache Spark to process millions of financial records, Spark MLlib to train a Random Forest classification model, and Scala GraphX to analyse relationships between financial accounts.

An interactive Streamlit dashboard presents transaction statistics, fraud patterns, model performance, feature importance, and graph analytics.

### Key Highlights

- Processes approximately 6.36 million financial transactions.
- Uses Apache Spark and PySpark for distributed data processing.
- Implements Random Forest using Spark MLlib.
- Handles severe class imbalance through class weighting.
- Uses Scala GraphX for transaction network analysis.
- Applies RDD-based distributed processing concepts.
- Evaluates model performance using Precision, Recall, F1-score, ROC-AUC, and PR-AUC.
- Provides interactive visualizations through Streamlit and Plotly.

---

## 2. Problem Statement

Financial fraud detection is challenging because financial datasets contain millions of transactions, while fraudulent activities represent only a very small percentage of the total records.

Traditional approaches may struggle with:

- Processing large volumes of transaction data.
- Identifying complex fraudulent transaction patterns.
- Handling highly imbalanced datasets.
- Understanding relationships between suspicious accounts.
- Presenting analytical results in an understandable format.

FraudStream addresses these challenges through distributed computing, machine learning, and graph-based analytics.

---

## 3. Objectives

1. Process large-scale financial transaction data efficiently.
2. Perform data cleaning and feature engineering using Apache Spark.
3. Develop a supervised machine learning model for fraud classification.
4. Handle class imbalance using class weighting.
5. Analyse financial account relationships using GraphX.
6. Evaluate model performance using multiple classification metrics.
7. Develop an interactive dashboard for financial fraud analytics.

---

## 4. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Data processing and machine learning |
| Apache Spark | Distributed data processing |
| PySpark | Python interface for Spark |
| Spark MLlib | Machine learning model development |
| Scala | Graph processing implementation |
| GraphX | Distributed graph analytics |
| RDD | Distributed data processing abstraction |
| Random Forest | Fraud classification |
| Streamlit | Interactive dashboard |
| Pandas | Data manipulation |
| Plotly | Interactive visualizations |
| CSV | Exporting analytical results |
| JSON | Storing structured metrics |

---

## 5. Dataset Information

FraudStream uses the PaySim financial transaction dataset.

### Dataset Statistics

| Metric | Value |
|---|---:|
| Total Transactions | 6,362,620 |
| Legitimate Transactions | 6,354,407 |
| Fraudulent Transactions | 8,213 |
| Fraud Percentage | 0.1291% |
| Legitimate Percentage | 99.8709% |

### Transaction Features

The dataset contains financial transaction attributes such as:

- Transaction type
- Transaction amount
- Sender account
- Receiver account
- Sender's previous balance
- Sender's new balance
- Receiver's previous balance
- Receiver's new balance
- Transaction time step
- Fraud label (`isFraud`)

The target variable is:

- `0` – Legitimate transaction
- `1` – Fraudulent transaction

This makes the problem a binary classification task.

---

## 6. System Architecture

The project consists of four major components:

1. Distributed data processing.
2. Machine learning and fraud classification.
3. Graph-based transaction analysis.
4. Interactive dashboard and visualization.

### Architecture Workflow

```text
              PaySim Dataset
                    |
                    v
             Apache Spark
                    |
                    v
          Data Preprocessing
                    |
                    v
           Feature Engineering
                    |
                    v
             Spark MLlib
                    |
                    v
             Random Forest
                    |
                    v
          Fraud Classification
                    |
          +---------+---------+
          |                   |
          v                   v
      Model Results       Scala GraphX
          |                   |
          |              Graph Analysis
          |                   |
          +---------+---------+
                    |
                    v
              CSV / JSON
                  Exports
                    |
                    v
             Streamlit App
                    |
                    v
           Interactive Dashboard
```

---

## 7. Distributed Data Processing – Apache Spark

Apache Spark is used to process the large transaction dataset efficiently.

Instead of processing all records on a single machine as one block, Spark divides the data into partitions and processes them in parallel.

### Main Responsibilities

- Loading transaction data.
- Data cleaning and preprocessing.
- Feature engineering.
- Distributed transformations.
- Preparing data for machine learning.
- Exporting analytical results.

### Why Apache Spark?

- Distributed processing capabilities.
- Parallel computation.
- In-memory processing.
- Fault tolerance.
- Integration with machine learning libraries.
- Support for large-scale datasets.

### Why PySpark?

PySpark provides a Python API for Apache Spark, allowing us to use Spark's distributed processing capabilities with Python.

---

## 8. Machine Learning – Random Forest

FraudStream uses Random Forest from Spark MLlib to classify financial transactions.

### What is Random Forest?

Random Forest is a supervised ensemble learning algorithm that combines multiple decision trees to generate predictions.

Each decision tree independently predicts a class, and the Random Forest combines their predictions to produce the final classification.

### Why Random Forest?

- Handles nonlinear relationships.
- Works with multiple transaction features.
- Combines multiple decision trees.
- Provides feature importance.
- Supports binary classification.
- Produces more stable predictions than relying on a single decision tree in many settings.

### Model Configuration

| Parameter | Configuration |
|---|---|
| Algorithm | Random Forest |
| Framework | Spark MLlib |
| Number of Trees | 50 |
| Maximum Depth | 8 |
| Problem Type | Binary Classification |
| Output | Fraud / Legitimate |

### Prediction Output

```text
0 = Legitimate Transaction
1 = Fraudulent Transaction
```

---

## 9. Handling Class Imbalance

One of the biggest challenges in financial fraud detection is class imbalance.

Our dataset contains only 0.1291% fraudulent transactions.

A model could predict every transaction as legitimate and still achieve approximately 99.87% accuracy.

However, it would fail to identify actual fraud.

### Approach Used: Class Weighting

FraudStream uses class weighting in Spark MLlib to give greater importance to the minority fraud class during training.

The class weight formula is:

```text
Weight(c) = N / (K × N_c)
```

Where:

- N = Total training records.
- K = Number of classes.
- N_c = Number of records belonging to class c.

The recorded fraud class weight was approximately **15.42**.

### Why Class Weighting?

- Gives greater importance to minority-class observations.
- Helps reduce the model's tendency to favour the majority class.
- Does not require generating synthetic transactions.
- Does not increase the actual number of fraud records.

Other approaches include:

- Oversampling.
- Undersampling.
- SMOTE.
- Threshold tuning.

The recorded implementation uses class weighting rather than SMOTE or random oversampling.

---

## 10. Graph Analytics – Scala GraphX

Fraud detection is not only about analysing individual transactions. Understanding relationships between accounts can also provide valuable insights.

FraudStream uses Scala GraphX to represent financial transactions as a distributed graph.

### Graph Representation

| Graph Component | FraudStream Representation |
|---|---|
| Vertex | Bank Account |
| Edge | Financial Transaction |
| Source | Sender Account |
| Destination | Receiver Account |
| Edge Attribute | Transaction information |

### Example

```text
       Account A
           |
           | Transaction
           v
       Account B
           |
           | Transaction
           v
       Account C
           |
           | Transaction
           v
       Account D
```

This structure helps investigate relationships between accounts involved in suspicious transactions.

### GraphX Responsibilities

- Reading transaction and account information.
- Creating account vertices.
- Creating transaction edges.
- Building distributed graphs.
- Performing graph analysis.
- Calculating network statistics.
- Exploring PageRank.

### Recorded Graph Statistics

| Metric | Result |
|---|---:|
| Vertices / Accounts | 3.27 Million |
| Edges / Transactions | 2.77 Million |
| Fraud Edges | 8,213 |
| Accounts Involved in Fraud Edges | 16,382 |

### PageRank

PageRank estimates the importance of a node based on its connections within a network.

In FraudStream, PageRank was explored to understand account connectivity.

However, the calculated scores were almost identical, so PageRank did not provide a useful fraud-risk ranking.

**Important:** PageRank measures network importance, not whether an account is fraudulent.

---

## 11. RDD – Resilient Distributed Dataset

RDD is one of the fundamental data abstractions in Apache Spark.

It stands for Resilient Distributed Dataset.

### Three Main Characteristics

- **Resilient:** Supports recovery from certain failures through lineage.
- **Distributed:** Data is divided across multiple partitions.
- **Dataset:** Represents a collection of records.

### How RDD Works

```text
       1 Million Records
               |
               v
        Spark Partitions
               |
        +------+------+ 
        |      |      |
        v      v      v
       P1     P2     P3
        |      |      |
        v      v      v
      Worker Worker Worker
        |      |      |
        +------+------+
               |
               v
        Combined Results
```

### RDD Operations

RDD operations are divided into two categories.

**Transformations**

Create a new RDD from an existing RDD.

```scala
val doubled = numbers.map(x => x * 2)

val filtered = numbers.filter(x => x > 10)
```

**Actions**

Trigger computation and return results.

```scala
doubled.collect()

filtered.count()
```

### Role of RDD in FraudStream

RDD concepts are important in the GraphX implementation because graph vertices and edges are distributed across Spark partitions.

They support parallel processing and provide the underlying distributed data processing abstraction.

---

## 12. Model Evaluation

FraudStream evaluates its Random Forest model using multiple performance metrics.

### Evaluation Metrics

| Metric | Purpose |
|---|---|
| Accuracy | Measures overall correct predictions |
| Precision | Measures how many predicted fraud cases were actually fraudulent |
| Recall | Measures how many actual fraud cases were detected |
| F1-score | Balances precision and recall |
| ROC-AUC | Evaluates classification ranking across thresholds |
| PR-AUC | Evaluates precision-recall performance across thresholds |

### Recorded Confusion Matrix

| Actual / Predicted | Predicted Normal | Predicted Fraud |
|---|---:|---:|
| Actual Normal | 1,289,262 | 3 |
| Actual Fraud | 2 | 4,256 |

### Confusion Matrix Explanation

- True Positive (TP): 4,256
- True Negative (TN): 1,289,262
- False Positive (FP): 3
- False Negative (FN): 2

### Why Precision and Recall Matter

**Precision:** Helps reduce false fraud alerts that could unnecessarily affect legitimate customers.

**Recall:** Helps identify a greater proportion of actual fraudulent transactions.

Both are important when developing a financial fraud detection system.

---

## 13. Feature Importance

Random Forest provides feature importance scores to understand which input variables contributed most to its predictions.

### Recorded Feature Importance

| Feature | Importance |
|---|---:|
| origin_error | 0.353593 |
| origin_balance_change | 0.224913 |
| origin_balance_after | 0.102217 |
| origin_balance_before | 0.059573 |
| amount_log | 0.055921 |

### Why Feature Importance?

- Helps understand model behaviour.
- Identifies influential input variables.
- Supports model interpretation.
- Helps investigate potentially useful features.

**Important:** Feature importance does not establish causation. The high importance of balance-derived features should be investigated for potential data leakage.

---

## 14. Streamlit Dashboard

Streamlit is used to create the interactive dashboard for presenting FraudStream's analytical results.

It provides a Python-based interface without requiring a separate frontend framework.

### Dashboard Features

The dashboard contains six main sections.

#### 1. Executive Overview

Displays:

- Total transactions.
- Fraud transactions.
- Legitimate transactions.
- Fraud rate.
- Total transaction amount.

#### 2. Fraud Analytics

Displays:

- Fraud distribution by transaction type.
- Fraud trends.
- Fraud percentages.
- Category-wise fraud counts.

Recorded fraud distribution:

| Transaction Type | Fraud Count |
|---|---:|
| CASH_OUT | 4,116 |
| TRANSFER | 4,097 |
| CASH_IN | 0 |
| PAYMENT | 0 |
| DEBIT | 0 |

#### 3. Transaction Intelligence

Analyses:

- Transaction amount distribution.
- Transaction types.
- Transaction volume.
- Large transactions.
- Transaction patterns.

#### 4. Model Performance

Displays:

- Precision.
- Recall.
- F1-score.
- PR-AUC.
- ROC-AUC.
- Confusion matrix.

#### 5. Feature Importance

Visualizes the most influential features used by the Random Forest model.

#### 6. GraphX Network

Presents:

- Number of vertices.
- Number of edges.
- Fraud-related edges.
- Accounts involved in fraudulent edges.
- Network statistics.

### Dashboard Technologies

| Library | Purpose |
|---|---|
| Streamlit | Dashboard interface |
| Pandas | Data loading and manipulation |
| JSON | Reading structured metrics |
| Plotly Express | Interactive charts |
| Plotly Graph Objects | Customized visualizations |

### Why Separate Spark and Streamlit?

Spark performs computationally expensive processing and machine learning.

Streamlit displays the results already generated by Spark.

This separation avoids retraining the model whenever someone opens the dashboard.

---

## 15. Dashboard Data Structure

The dashboard reads exported CSV and JSON files.

```text
dashboard/
│
├── app.py
│
└── data/
    ├── amount_distribution.csv
    ├── confusion_matrix.csv
    ├── dataset_summary.json
    ├── feature_importance.csv
    ├── fraud_by_type.csv
    ├── fraud_trend.csv
    ├── graph_metrics.json
    └── model_metrics.json
```

### Why CSV and JSON?

| CSV | JSON |
|---|---|
| Stores tabular data | Stores structured key-value data |
| Suitable for charts | Suitable for metrics |
| Read using Pandas | Read using Python JSON |
| Contains rows and columns | Contains objects and arrays |

### Reading Exported Data

```python
import pandas as pd
import json

df = pd.read_csv(
    "dashboard/data/fraud_by_type.csv"
)

with open(
    "dashboard/data/model_metrics.json"
) as file:
    metrics = json.load(file)
```

---

## 16. Plotly Visualizations

Plotly is used to create interactive charts.

Examples include:

### Bar Chart

```python
import plotly.express as px

fig = px.bar(
    fraud_by_type,
    x="transaction_type",
    y="fraud_count",
    title="Fraud by Transaction Type"
)
```

### Pie Chart

```python
fig = px.pie(
    fraud_by_type,
    names="transaction_type",
    values="fraud_count",
    title="Fraud Distribution"
)
```

### Displaying Charts

```python
st.plotly_chart(
    fig,
    use_container_width=True
)
```

Users can:

- Hover over values.
- Zoom into chart areas.
- Hide or show categories.
- Explore individual data points.

---

## 17. Project Directory Structure

```text
FraudStreamFresh/
│
├── dashboard/
│   ├── app.py
│   │
│   └── data/
│       ├── amount_distribution.csv
│       ├── confusion_matrix.csv
│       ├── dataset_summary.json
│       ├── feature_importance.csv
│       ├── fraud_by_type.csv
│       ├── fraud_trend.csv
│       ├── graph_metrics.json
│       └── model_metrics.json
│
├── data/
│   └── PaySim dataset
│
├── src/
│   └── Spark processing and ML components
│
├── graphx/
│   └── Scala GraphX implementation
│
├── README.md
│
└── requirements.txt
```

*Note: The exact source-code filenames and complete folder structure should be updated to match the actual GitHub repository.*

---

## 18. Installation and Execution

### Prerequisites

Install the following:

- Python
- Apache Spark
- Java
- Scala
- Required Python libraries
- Streamlit

### Step 1: Clone the Repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>

cd FraudStreamFresh
```

### Step 2: Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Ubuntu/Linux:

```bash
source .venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Run the Spark Pipeline

Execute the project's PySpark processing and machine learning scripts using their configured entry points.

### Step 5: Run the GraphX Component

Compile and execute the Scala GraphX implementation using the project's configured Spark and Scala environment.

### Step 6: Run the Streamlit Dashboard

```bash
streamlit run dashboard/app.py
```

### Step 7: Open the Dashboard

```text
http://localhost:8501
```

**Note:** The Spark and GraphX execution commands depend on the actual script names and build configuration in the repository.

---

## 19. Key Project Outcomes

FraudStream demonstrates how distributed computing, machine learning, and graph analytics can work together in a financial fraud detection workflow.

| Component | Outcome |
|---|---|
| Apache Spark | Distributed processing of 6.36M transactions |
| Spark MLlib | Random Forest fraud classification |
| Class Weighting | Addresses minority-class imbalance |
| Scala GraphX | Account relationship analysis |
| RDD | Distributed processing and fault tolerance |
| Streamlit | Interactive analytical dashboard |
| Plotly | Interactive data visualization |

---

## 20. Limitations

- The model's performance needs further validation on unseen and temporally separated transaction data.
- High model scores may be affected by potential feature leakage.
- PageRank did not produce a useful fraud-risk ranking because the calculated scores were almost identical.
- Graph connectivity alone cannot establish fraudulent intent.
- The current dashboard displays exported results rather than performing real-time model inference.
- The system requires further testing before production financial deployment.

---

## 21. Future Enhancements

Potential improvements include:

1. Real-time transaction processing using Apache Kafka and Spark Structured Streaming.
2. Integration of real-time fraud alerts.
3. Advanced graph algorithms for suspicious account relationship analysis.
4. Temporal validation and leakage-resistant feature engineering.
5. Model threshold optimization.
6. Improved fraud-risk scoring.
7. Interactive network visualization.
8. Model monitoring and periodic retraining.
9. Deployment through cloud infrastructure.
10. Integration with financial monitoring systems.

---

## 22. Conclusion

FraudStream demonstrates the application of Big Data technologies and machine learning in financial fraud detection.

By combining Apache Spark, PySpark MLlib, Random Forest, Scala GraphX, RDD-based distributed processing, and Streamlit, the project provides an integrated approach to transaction-level fraud classification and account-level network analysis.

The system demonstrates how large-scale transaction datasets can be processed, analysed, evaluated, and presented through an interactive analytics dashboard.

---

## 23. Author

**Project:** FraudStream – Distributed Financial Fraud Detection & Network Analytics

**Domain:** Big Data Analytics | Machine Learning | Financial Fraud Detection

**Technologies:** Python, PySpark, Apache Spark, Spark MLlib, Scala, GraphX, Streamlit, Plotly

---

*If you find this project interesting, consider giving the repository a ⭐ on GitHub.*
