# Breast Cancer Prediction

A machine learning web app that predicts whether a breast tumor is benign or malignant from cell measurements, built with scikit-learn and Streamlit.

**Live demo:** [Try the app here](https://breast-cancer-prediction-ds8gpxugzmhjeaceyvhhwu.streamlit.app/)

> Educational project only. Not a medical diagnosis tool.

## Features
- Trained classification model saved with joblib
- Interactive Streamlit page with input fields and a Predict button
- Full notebook covering exploration, cleaning, model comparison and evaluation

## Project files
- `app.py`: the Streamlit app
- `breast_cancer_model.joblib`: the trained model
- `Breast_Cancer_Prediction.ipynb`: the notebook
- `breast_cancer_dataset.csv`: the dataset
- `Project_Report.pdf`: one-page report
- `requirements.txt`: dependencies

## Run locally
```bash
pip install -r requirements.txt
python -m streamlit run app.py
```

## Tech stack
Python, pandas, NumPy, scikit-learn, Streamlit, joblib
