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
│
├── app/                  # Retrieval, RAG and evaluation modules
├── data/                 # Dataset and generated data files
├── guardrails/           # Input and output safety guardrails
├── models/               # Trained models and retrieval index
├── prompts/              # Prompts for triage, RAG and evaluation
├── reports/              # Evaluation results and project reports
├── scripts/              # Data processing and model training scripts
├── src/                  # Core source code
│
├── .gitignore
├── README.md
└── requirements.txt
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

### Part B: Predictive Modelling

- Delivery-time prediction
- Order cancellation-risk classification
- Model evaluation and comparison
- Neural-network challenger model

### Part C: Customer and Restaurant Segmentation

- Customer segmentation using clustering
- Restaurant analysis
- Anomaly detection
- Recommendation system

### Part D: Intelligent Customer Support Assistant

- Ticket triage
- Help-center document indexing
- Dense and sparse retrieval
- Hybrid retrieval and reranking
- RAG-based answer generation
- Input and output guardrails
- Retrieval and answer evaluation

### Part E: Serving, MLOps and Responsible AI

- Model serving
- Monitoring and model evaluation
- Responsible AI practices

## Setup Instructions

1. Clone the repository:

```bash
git clone https://github.com/sakshi-0913/Zomato-Order-Intelligence-Platform.git
```

2. Navigate to the project directory:

```bash
cd Zomato-Order-Intelligence-Platform
```

3. Create a virtual environment:

```bash
python -m venv .venv
```

4. Activate the virtual environment on Windows:

```bash
.venv\Scripts\activate
```

5. Install dependencies:

```bash
pip install -r requirements.txt
```

## Running the Project

Run scripts from the project root directory.

Example:

```bash
python data/generate_data.py
```

Individual scripts for data processing, model training, retrieval indexing, and evaluation are available in the `scripts/` and `app/` directories.

## Reproducibility

- Synthetic data generator seed: `2026`
- Machine learning random seed: `42`

## Reports and Evaluation

The `reports/` directory contains project documentation, model evaluation results, retrieval comparisons, guardrail evaluations, and other assessment outputs.

## Project Status

- Part A: Data Foundation and Statistical Audit — Completed
- Part B: Predictive Modelling — Completed
- Part C: Customer and Restaurant Segmentation — Completed
- Part D: Intelligent Customer Support Assistant — In Progress
- Part E: Serving, MLOps and Responsible AI — Pending
## Author

**Sakshi Girase**--------------------------------------------

GitHub: [sakshi-0913](https://github.com/sakshi-0913)
