@echo off
cd /d "%~dp0"
if not exist model.pkl (
    echo Model not found. Running setup...
    python setup.py
)
echo Starting app...
python -m streamlit run app.py
pause
