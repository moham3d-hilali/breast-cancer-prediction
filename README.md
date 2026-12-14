# Breast Cancer Prediction Project

## Deliverables
- `Breast_Cancer_Prediction.ipynb` — clean Jupyter notebook with data preparation, training, evaluation, and model saving.
- `breast_cancer_model.joblib` — trained scikit-learn Pipeline (StandardScaler + LogisticRegression).
- `app.py` — Streamlit app with 30 input fields and a Predict button.
- `Project_Report.pdf` — one-page project report.
- `breast_cancer_dataset.csv` — dataset copy with readable target labels.

## Dataset choice
Wisconsin Diagnostic Breast Cancer dataset distributed by scikit-learn. It is used as an alternative because the course dataset list and Drive files were not included with the request. The assignment announcement allows a similar alternative dataset.

## Setup
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

## Run the notebook
Open `Breast_Cancer_Prediction.ipynb` in Jupyter Notebook or VS Code and run all cells from top to bottom.

## Run the Streamlit app
Run this command from the project folder:
```bash
streamlit run app.py
```
The browser will open the prediction page.

## Target meaning
- `0` = Benign
- `1` = Malignant

## Important limitation
This is an educational demonstration only, not a medical diagnostic tool. It must not be used for patient care or treatment decisions.
