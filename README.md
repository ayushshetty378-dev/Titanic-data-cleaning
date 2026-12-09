# Titanic Survival Prediction – Machine Learning Project

## Project Overview
This project uses Machine Learning to predict whether a Titanic passenger would survive based on passenger information such as age, gender, passenger class and other features.

The project started with data cleaning and exploratory data analysis and was upgraded into a complete ML prediction web application using Streamlit.

## Live Demo
[Open Titanic Survival Prediction Website](YOUR_STREAMLIT_URL)

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Matplotlib / Seaborn
- Joblib

## Machine Learning Models
- Logistic Regression
- Decision Tree
- Random Forest

## Model Performance

| Model | Accuracy | F1 Score |
|---|---:|---:|
| Logistic Regression | 80.4% | 72.4% |
| Decision Tree | 76.0% | 65.0% |
| Random Forest | 79.3% | 74.1% |

Random Forest was selected based on its F1 score.

## Project Features
- Data cleaning and preprocessing
- Exploratory data analysis
- Model training and evaluation
- Passenger survival prediction
- Interactive Streamlit web application
- Prediction probability display

## How to Run Locally
```bash
cd webapp
pip install -r requirements.txt
streamlit run app.py
```

## Project Structure
See the repository folders for the data cleaning scripts, web application, trained model and evaluation files.

## Author
Ayush Shetty

## Disclaimer
Predictions are model estimates for educational purposes and are not historical guarantees.
