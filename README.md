# Modelia

**From Data to Intelligence.**

Modelia is a general-purpose Machine Learning platform built with Python and Streamlit.
It aims to let users upload a tabular dataset, explore it, train and compare
supervised Machine Learning models, make predictions and understand the factors
behind those predictions.

> **Status:** early development. Features are added step by step; see
> *Implemented Features* below for what currently works.

## Planned Features

- Dataset upload and validation (CSV)
- Exploratory Data Analysis (statistics, missing values, distributions, correlations)
- Data preprocessing (encoding, scaling, train/test split, pipelines)
- Classification and regression models (Logistic/Linear Regression, Decision Tree, Random Forest, KNN, Gradient Boosting, XGBoost)
- Model evaluation and comparison (metrics, confusion matrix, cross-validation)
- Explainable AI (feature importance, SHAP)
- Predictions on new data

## Implemented Features

- **Dataset upload** (`pages/1_Upload_Dataset.py`, `modelia/data_loader.py`): upload a CSV file,
  automatic separator detection (comma, semicolon, tab, `|`), validation with clear error
  messages, dataset summary, preview, and detection of numerical and categorical columns.

## Example Dataset

`data/bank-full.csv` is the [UCI Bank Marketing dataset](https://archive.ics.uci.edu/dataset/222/bank+marketing)
(45,211 rows, 17 columns): data from direct marketing phone campaigns of a Portuguese bank.
The goal is to predict whether a client subscribes to a term deposit (column `y`).

> Moro, S., Rita, P., & Cortez, P. (2014). *Bank Marketing* [Dataset]. UCI Machine Learning Repository.
> https://doi.org/10.24432/C5K306 — licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Tech Stack

| Area | Tools |
|---|---|
| Language | Python |
| Data processing | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn, Plotly |
| Machine Learning | Scikit-learn, XGBoost |
| Explainable AI | SHAP |
| Interface | Streamlit |
| Testing | Pytest |

## Project Structure

```
modelia/
├── app.py           # Streamlit entry point
├── pages/           # Streamlit application pages
├── modelia/         # Core Machine Learning logic (no interface code)
├── tests/           # Pytest tests
├── data/            # Example datasets
├── models/          # Saved trained models (not tracked by Git)
├── notebooks/       # Jupyter notebooks for experiments
└── requirements.txt # Python dependencies
```

## Installation

Requires **64-bit Python** (3.10 or later; tested with 3.13).

```bash
git clone https://github.com/asmaameur/modelia.git
cd modelia

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

## Usage

```bash
streamlit run app.py
```

## Running the Tests

```bash
python -m pytest
```

## Author

Asma Ameur
