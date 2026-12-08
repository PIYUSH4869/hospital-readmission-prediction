@echo off
cd /d "%~dp0"
echo Starting Hospital Readmission Prediction Streamlit App...
python -m streamlit run app.py
pause
