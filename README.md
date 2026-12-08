# Hospital Readmission Prediction

A Streamlit demonstration app that estimates 30-day hospital readmission risk with a trained Logistic Regression pipeline.

## Project files

- `app.py` — Streamlit interface and prediction flow.
- `readmission_model.pkl` — Trained preprocessing and classification pipeline used by the app.
- `requirements.txt` — Python dependencies.
- `run_app.bat` — Windows launcher.

The source notebook is not included because it contains embedded row-level dataset output. Dataset files and archives are excluded from this repository.

## Run locally

```bash
python -m venv .venv
```

Activate the environment, then install dependencies and launch the app:

```bash
pip install -r requirements.txt
streamlit run app.py
```

On Windows, you can also run `run_app.bat` after installing the dependencies.

## Model details

The app loads `readmission_model.pkl` from the project directory and uses a 0.3 decision threshold. Inputs include age, gender, blood pressure, cholesterol, BMI, diabetes, hypertension, medication count, length of stay, and discharge destination.

## Important

This is a student machine learning demonstration trained on synthetic data. It is not intended for diagnosis, treatment, or real clinical decision-making. Do not enter real patient information.
