# Zomato Order Intelligence Platform

## Project Overview

The **Zomato Order Intelligence Platform** is an end-to-end data science and machine learning project designed to improve food delivery operations through predictive analytics, customer segmentation, and an AI-powered customer support assistant.

The platform focuses on:

- Food delivery time (ETA) prediction
- Order cancellation-risk prediction
- Customer and restaurant segmentation
- Anomaly detection and recommendation systems
- Retrieval-Augmented Generation (RAG) based customer support
- Model serving, monitoring, and responsible AI practices

## Project Structure

```text
Zomato Order Intelligence Platform/
|
+-- app/
+-- data/
+-- docs/
+-- guardrails/
+-- logs/
+-- mlops/
+-- models/
+-- prompts/
+-- reports/
+-- scripts/
+-- src/
+-- tests/
|
+-- .dockerignore
+-- .gitignore
+-- Dockerfile
+-- README.md
+-- requirements.txt
```

## Technologies Used

- **Programming:** Python
- **Data Analysis:** Pandas, NumPy, SciPy
- **Visualization:** Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn
- **Deep Learning:** PyTorch
- **Natural Language Processing:** Sentence Transformers
- **Information Retrieval:** BM25, ChromaDB
- **Version Control:** Git and GitHub

## Project Components

### Part A: Data Foundation and Statistical Audit

- Data cleaning and preprocessing
- Missing-value treatment
- Outlier detection
- Exploratory data analysis
- Statistical hypothesis testing
- NumPy and Pandas analysis
- Data validation and train-test splitting

### Part B: Predictive Modelling

- Delivery-time prediction
- Order cancellation-risk classification
- Feature engineering
- Model evaluation and comparison
- Hyperparameter tuning
- Neural-network challenger model

### Part C: Customer and Restaurant Segmentation

- Customer segmentation using clustering
- Restaurant analysis
- Anomaly detection
- Recommendation system
- PCA-based analysis

### Part D: Intelligent Customer Support Assistant

- Ticket triage
- Help-center document indexing
- Dense and sparse retrieval
- Hybrid retrieval and reranking
- RAG-based answer generation
- Input and output guardrails
- Retrieval and answer evaluation

### Part E: Serving, MLOps and Responsible AI

- FastAPI model serving
- API validation and testing
- Pipeline release gates
- Model monitoring
- Data drift detection
- Fairness evaluation
- Privacy classification
- Human oversight and responsible AI practices

## Setup Instructions

### 1. Clone the repository

```bash
git clone https://github.com/sakshi-0913/Zomato-Order-Intelligence-Platform.git
```

### 2. Navigate to the project directory

```bash
cd Zomato-Order-Intelligence-Platform
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the virtual environment on Windows

```powershell
.venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
python -m pip install -r requirements.txt
```

## Running the Project

Run commands from the project root directory.

### Generate Data

```bash
python data/generate_data.py
```

### Part A: Data Foundation

```bash
python -m scripts.partA_validate
python -m scripts.partA_split_data
python -m scripts.partA_outliers
python -m scripts.partA_imputation
python -m scripts.partA_eda
python -m scripts.partA_hypothesis_tests
python -m scripts.partA_merge_analysis
python -m scripts.partA_numpy_analysis
```

### Part B: Predictive Modelling

Run the ETA and cancellation-risk model stages:

```powershell
python -m scripts.partB_eta
python -m scripts.eta_validation_grid
python -m scripts.tune_eta
python -m scripts.finalize_eta
python -m scripts.build_eta_experiment_log
python -m scripts.partB_cancle
python -m scripts.partB_neural
```

### Part C: Customer Intelligence

```powershell
python -m scripts.partC_segmentation
python -m scripts.partC_anomaly
python -m scripts.partC_recommender
```

### Part D: Customer Support Assistant

```powershell
python -m scripts.partD_build_index
python -m scripts.partD_triage
```

### Part E: Serving, MLOps and Responsible AI

Run the fairness evaluation:

```powershell
python -m scripts.partE_fairness_evaluation
```

Run the complete release-gate verification:

```powershell
python -m mlops.pipeline_gates
```

The release-gate script checks data quality, model performance, and prediction outputs. All three gates must pass before release.

Run the API monitoring load test:

```powershell
python tests/monitoring_load_test.py
```

The test sends 200 requests (100 ETA and 100 cancellation-risk requests), verifies monitoring counters, and reports P50, P95 and P99 latency for each endpoint.

Run the drift monitoring experiment:

```powershell
python -m mlops.run_drift_experiment
```

The experiment compares the training dataset against the original and deliberately shifted test datasets using the Kolmogorov-Smirnov (KS) test and Population Stability Index (PSI).

Results are saved to:

- `data/test_shifted.csv`
- `reports/partE_drift_experiment_results.csv`

The experiment verifies that deliberately introduced distance and weather distribution shifts can be detected.

### Start the API

Run the following command from the project root:

```powershell
python -m uvicorn app.main:app --host 127.0.0.1 --port 8001
```

Open the API documentation at:

`http://127.0.0.1:8001/docs`

### API Testing

```powershell
python tests/api_checks.py
```

## Data Dictionary

### Generated Dataset Files

| File | Description |
|---|---|
| `orders.csv` | Raw food delivery orders containing order details, timestamps, delivery time, cancellation status, payment information, and operational features. |
| `restaurants.csv` | Restaurant details including restaurant ID, city, cuisine, and preparation-related information. |
| `customers.csv` | Customer details including customer ID, city, and customer-related attributes. |
| `anomaly_truth.csv` | Ground-truth labels identifying anomalous records for anomaly detection evaluation. |
| `interactions.csv` | Customer-restaurant interaction records used for recommendation system development. |
| `tickets.csv` | Customer support tickets used for ticket classification and triage. |
| `help_center.json` | Help-center knowledge documents used for retrieval-augmented generation. |
| `golden_set.json` | Evaluation questions and reference answers for support assistant assessment. |
| `oos_questions.json` | Out-of-scope questions used to evaluate support assistant refusal behaviour. |

### Orders Dataset Column Dictionary

| Column | Description |
|---|---|
| `order_id` | Unique identifier for each food delivery order. |
| `customer_id` | Identifier of the customer who placed the order. |
| `restaurant_id` | Identifier of the restaurant receiving the order. |
| `city` | City where the order was placed. |
| `order_ts` | Timestamp when the order was placed. |
| `items` | Number of items in the order. |
| `order_value_inr` | Total order value in Indian Rupees. |
| `distance_km` | Distance between restaurant and customer in kilometres. |
| `prep_time_min` | Restaurant food preparation time in minutes. |
| `rider_load` | Number of orders assigned to the delivery rider. |
| `weather` | Weather condition during delivery. |
| `payment_mode` | Payment method selected by the customer. |
| `promo_used` | Indicates whether a promotional offer was used. |
| `delivery_time_min` | Actual delivery time in minutes. |
| `cancelled` | Indicates whether the order was cancelled (1) or not cancelled (0). |
| `refund_issued` | Indicates whether a refund was issued for the order. |

### Processed Dataset Files

| File | Description |
|---|---|
| `train.csv` | Training dataset after cleaning, stratified splitting, and outlier flagging, retaining missing feature values. |
| `test.csv` | Testing dataset after cleaning, stratified splitting, and outlier flagging, retaining missing feature values. |
| `train_imputed.csv` | Training dataset after applying training-derived imputation values. |
| `test_imputed.csv` | Testing dataset after applying training-derived imputation values. |

## Reproducibility

- Synthetic data generator seed: `2026`
- Machine learning random seed: `42`
- Train-test split: 80:20
- Stratified splitting based on the cancellation target.

## Reports and Evaluation

The `reports/` directory contains:

- Data cleaning and EDA reports
- Statistical hypothesis testing results
- ETA and cancellation model evaluation
- Neural-network challenger evaluation
- Customer segmentation and anomaly detection results
- Recommendation system results
- Support assistant and retrieval evaluation
- Guardrail evaluation results
- Drift monitoring and fairness reports
- Responsible AI documentation

## Project Status

- Part A: Data Foundation and Statistical Audit — Completed
- Part B: Predictive Modelling — Completed
- Part C: Customer and Restaurant Segmentation — Completed
- Part D: Intelligent Customer Support Assistant — Completed
- Part E: Serving, MLOps and Responsible AI — Implemented

## Author

**Sakshi Girase**

GitHub: [sakshi-0913](https://github.com/sakshi-0913)