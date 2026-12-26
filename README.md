# Modelia

**From Data to Intelligence.**

Modelia is a general-purpose Machine Learning platform built with Python and Streamlit.
Upload a table of data (CSV), explore it, train and compare several Machine Learning
models, understand what drives their predictions and use the best model on new data —
all from the browser, without writing code.

It handles **supervised learning on tabular data**: classification (predict a category,
such as yes/no) and regression (predict a number, such as a price).

**Live demo:** [modelia.streamlit.app](https://modelia.streamlit.app/)
(hosted on Streamlit Community Cloud; the app may take a moment to wake up).

## Features

| Step | What you can do |
|---|---|
| **Upload dataset** | Upload a CSV file. The separator (comma, semicolon, tab, `\|`) is detected automatically. Invalid files get a clear error message. Numerical and categorical columns are identified. |
| **Explore data** | Empty cells and *hidden* missing values (placeholder texts such as `"unknown"`), statistics, outliers (IQR rule), distributions and a correlation heatmap. |
| **Preprocessing** | Choose the target column and the problem type (suggested automatically), drop columns (identifiers, data leakage), decide how to treat placeholders, scale numbers and choose the test set size. Warns about columns that look like identifiers. |
| **Train models** | Train several models at once and adjust their main hyperparameters with sliders. Save the trained models to disk. |
| **Evaluate models** | Compare the models on the testing set, see the confusion matrix, detect overfitting (train vs. test score) and run 5-fold cross-validation. |
| **Explain models** | Permutation feature importance for every model, plus SHAP explanations for tree and linear models: which columns push predictions the most, globally and for one row. |
| **Predict** | Load a saved model and predict for one row (a form generated from the model) or many rows (a CSV file), with probabilities. Results can be downloaded. |

A **Home** page shows where you are in the workflow and what to do next.

### Models

| Classification | Regression |
|---|---|
| Logistic Regression | Linear Regression |
| Decision Tree | Decision Tree |
| Random Forest | Random Forest |
| K-Nearest Neighbors | K-Nearest Neighbors |
| Gradient Boosting | Gradient Boosting |

**Metrics:** accuracy, precision, recall, F1-score and ROC-AUC for classification;
MAE, RMSE and R² for regression. Models are ranked by F1-score (classification) or
R² (regression).

## Screenshots

Examples with the bank marketing dataset (see below).

**Home:** the workflow and what to do next.

![Home page with the workflow steps and their status](docs/screenshots/home.png)

**Explore data:** distribution of a column.

![Histogram of the age column](docs/screenshots/explore.png)

**Evaluate models:** comparison of the models, overfitting warning and confusion matrix.

![Model comparison table and confusion matrix of Gradient Boosting](docs/screenshots/evaluate.png)

**Explain models:** what pushed one prediction toward "yes" (red) or "no" (blue), with SHAP.

![SHAP contributions of each column for one client](docs/screenshots/explain.png)

**Predict:** a form generated from a saved model, with the predicted class and probabilities.

![Prediction form and its result](docs/screenshots/predict.png)

## How It Works

The Streamlit pages only handle the interface. All the Machine Learning logic lives in
the `modelia/` package, so it can be tested without the interface.

```mermaid
flowchart LR
    A[CSV file] --> B[data_loader<br/>load and validate]
    B --> C[eda<br/>explore]
    B --> D[preprocessing<br/>target, split,<br/>encoding, scaling]
    D --> E[training<br/>pipeline = preprocessing + model]
    E --> F[evaluation<br/>metrics, overfitting,<br/>cross-validation]
    E --> G[explainability<br/>permutation importance,<br/>SHAP]
    E --> H[(models/<br/>saved pipelines)]
    H --> I[prediction<br/>new data]
```

Some design choices:

- **No data leakage.** The data is split into training and testing sets *before*
  anything is learned. Missing-value filling, one-hot encoding and scaling are part of a
  scikit-learn `Pipeline`, fitted on the training set only. Cross-validation refits the
  whole pipeline inside each fold.
- **Stratified split** for classification, so both sets keep the same proportion of each
  class. `random_state=42` makes every split and model reproducible.
- **One saved file = everything needed to predict.** A saved model contains the fitted
  pipeline (preprocessing + model), the expected columns and the settings used, so new
  data is prepared exactly like the training data.
- **Imbalanced targets.** For yes/no targets, precision, recall and F1 are calculated for
  the rarer class, which is usually the one that matters.

## Example: Bank Marketing Dataset

`data/bank-full.csv` is the [UCI Bank Marketing dataset](https://archive.ics.uci.edu/dataset/222/bank+marketing)
(45,211 rows, 17 columns): data from direct marketing phone campaigns of a Portuguese bank.
The goal is to predict whether a client subscribes to a term deposit (column `y`).

> Moro, S., Rita, P., & Cortez, P. (2014). *Bank Marketing* [Dataset]. UCI Machine Learning Repository.
> https://doi.org/10.24432/C5K306 — licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

What the exploration shows:

- **Imbalanced target:** 88.3% "no", 11.7% "yes".
- **Hidden missing values:** 52,124 cells contain the text `"unknown"`.
- **Data leakage:** `duration` (length of the call) is only known *after* the call, when
  the outcome is already decided. It must be dropped to build a realistic model.

### Results

Settings: `duration` dropped, every other option at its default (placeholders kept as a
category, standardization on, 20% test set — 36,168 training and 9,043 testing rows),
default hyperparameters.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Train F1 |
|---|---|---|---|---|---|---|
| **Gradient Boosting** | 0.894 | 0.659 | 0.199 | **0.306** | **0.802** | 0.333 |
| K-Nearest Neighbors | 0.887 | 0.553 | 0.198 | 0.291 | 0.703 | 0.434 ⚠ |
| Logistic Regression | 0.893 | 0.663 | 0.179 | 0.281 | 0.772 | 0.277 |
| Random Forest | 0.895 | 0.708 | 0.167 | 0.271 | 0.798 | 0.319 |
| Decision Tree | 0.893 | 0.695 | 0.148 | 0.245 | 0.706 | 0.256 |

⚠ = possible overfitting (train F1 more than 0.10 above test F1).

How to read these results:

- **Accuracy is misleading here.** Every model reaches about 89%, but always answering
  "no" would already give 88.3%. F1 and ROC-AUC tell the models apart.
- **Gradient Boosting** is the best model. Its 5-fold cross-validation F1 is
  **0.312 ± 0.013**, close to its test score, so the result is stable.
- **Recall is low (about 0.2):** with the default decision threshold, the models find only
  1 in 5 clients who subscribe. The task is genuinely hard once `duration` is removed.
- **Most important columns** (permutation importance, Gradient Boosting): `month` and
  `contact`, far ahead of `age`, `poutcome` and `housing`.

These numbers are reproduced by running the app with the settings above.

## Tech Stack

| Area | Tools |
|---|---|
| Language | Python |
| Data processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Explainable AI | SHAP |
| Visualization | Plotly |
| Interface | Streamlit |
| Testing | Pytest |

## Project Structure

```
modelia/
├── app.py                 # Streamlit entry point: navigation and sidebar
├── app_pages/             # One file per page of the interface
│   ├── home.py
│   ├── upload.py
│   ├── explore.py
│   ├── preprocessing.py
│   ├── train.py
│   ├── evaluate.py
│   ├── explain.py
│   └── predict.py
├── modelia/               # Machine Learning logic (no interface code)
│   ├── data_loader.py     # Load and validate CSV files
│   ├── eda.py             # Exploratory data analysis
│   ├── charts.py          # Plotly charts
│   ├── preprocessing.py   # Target, train/test split, preprocessing pipeline
│   ├── models.py          # Model catalog and hyperparameters
│   ├── training.py        # Train, save and load models
│   ├── evaluation.py      # Metrics, overfitting, cross-validation
│   ├── explainability.py  # Permutation importance and SHAP
│   ├── prediction.py      # Predictions on new data
│   └── session.py         # Shared state between the pages
├── tests/                 # Pytest tests
├── data/                  # Example dataset
├── models/                # Saved models (not tracked by Git)
├── notebooks/             # Jupyter notebooks for experiments
├── .streamlit/config.toml # Theme (light and dark modes)
├── requirements.txt       # Dependencies to run the app
└── requirements-dev.txt   # Extra development tools (Jupyter)
```

## Installation

Requires **64-bit Python 3.12 or later** (tested with Python 3.13).

```bash
git clone https://github.com/asmaameur/modelia.git
cd modelia

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
# Optional, for the notebooks:
pip install -r requirements-dev.txt
```

## Usage

```bash
streamlit run app.py
```

The app opens in your browser. Follow the workflow on the Home page:
upload `data/bank-full.csv` (or your own CSV file), explore it, prepare it, train,
evaluate and explain the models, then save them and make predictions.

## Running the Tests

```bash
python -m pytest
```

The tests cover the `modelia/` package (data loading, preprocessing, training,
evaluation, explainability, prediction) and include smoke tests that open every page
of the app and run the full workflow.

## Limitations

- Tabular data and supervised learning only (classification and regression).
- SHAP explanations are available for tree and linear models; for classification, only
  with two classes. K-Nearest Neighbors is explained with permutation importance only.
- In the live demo, saved models are temporary: they disappear when the app restarts.
  Train and save a model before using the Predict page.
- Saved models are loaded with `joblib`, which can run code: only load model files that
  Modelia created.

## Author

Asma Ameur
