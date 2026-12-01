@echo off
cd /d "%~dp0"
py -c "import streamlit, yfinance, statsmodels, plotly, anthropic, google.genai" 2>nul || (
    echo Installing packages, first run only...
    py -m pip install -r requirements.txt
)
py -m streamlit run app.py --server.showEmailPrompt false
if errorlevel 1 pause
