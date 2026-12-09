# Titanic Survival Prediction — End-to-End ML + Website
# Phase 2: Machine Learning Web Application
A beginner-friendly B.Tech AIML mini project upgraded from a data-cleaning script into a complete machine-learning application.

## Features

- Loads the Titanic training dataset.
- Preprocesses missing numerical and categorical values.
- Uses a scikit-learn `Pipeline` and `ColumnTransformer`.
- Trains and compares Logistic Regression, Decision Tree and Random Forest.
- Evaluates models using accuracy, precision, recall and F1-score.
- Saves the best model and evaluation metrics.
- Provides a Streamlit website for interactive predictions.

## Project structure

```text
Titanic-data-cleaning/
│
├── README.md
├── titanic.py
├── train.csv
├── scikit_setup.md
│
├── figures/
│   ├── age_distribution.png
│   └── age_by_survival.png
│
└── webapp/
    ├── README.md
    ├── app.py
    ├── train_model.py
    ├── download_data.py
    ├── requirements.txt
    │
    └── models/
        ├── best_model.joblib
        └── metrics.json
```

The `models` files are created after training. The `data/train.csv` file is downloaded by the data script.

## Run on Windows 10

Open Command Prompt inside this project folder.

### 1. Check Python

```bash
python --version
```

Use a current Python 3 version. Do not follow the old Python 2.7 setup instructions in the original setup note.

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install libraries

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Download the dataset

```bash
python download_data.py
```

This downloads the Titanic CSV dataset into `data/train.csv`. If you already downloaded the Kaggle `train.csv`, copy it into the `data` folder instead.

Dataset source used in the original project:
https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv

### 5. Train and evaluate the models

```bash
python train_model.py
```

The script prints the evaluation metrics and saves the selected model to `models/best_model.joblib`.

### 6. Start the website

```bash
streamlit run app.py
```

Streamlit will display a local URL, usually `http://localhost:8501`. Open it in your browser.

## Input features

| Feature | Meaning |
|---|---|
| Pclass | Passenger class: 1, 2 or 3 |
| Sex | Passenger sex |
| Age | Passenger age |
| SibSp | Siblings / spouses aboard |
| Parch | Parents / children aboard |
| Fare | Ticket fare |
| Embarked | Port: S, C or Q |

## Preprocessing

The original mini project dropped `Cabin`, `PassengerId`, `Name` and `Ticket`; used median imputation for `Age`; mode imputation for `Embarked`; encoded `Sex`; and one-hot encoded `Embarked`.

This upgraded model uses the same core predictive fields but performs preprocessing inside a fitted scikit-learn pipeline:
- Numerical missing values: median imputation.
- Categorical missing values: most-frequent imputation.
- Categorical encoding: one-hot encoding with unknown-category handling.
- Numerical scaling: standardization.

The preprocessing is fitted on the training split only, reducing data leakage.

## Important note about synthetic data

The original `titanic.py` can generate synthetic stand-in rows if the real CSV is missing. Those rows are for pipeline testing only. This upgraded project intentionally requires the real Titanic CSV for model training and evaluation. Do not report results from synthetic data as real Titanic model performance.

## Limitations

- This is an educational model trained on historical Titanic data.
- Predictions are estimates, not certainties.
- The dataset is small and reflects historical circumstances; it should not be used for real-world decisions about people.
- Test-set metrics are not a guarantee of performance on other datasets.

## Suggested project title

**Titanic Survival Prediction Using Machine Learning with Web-Based Deployment**
