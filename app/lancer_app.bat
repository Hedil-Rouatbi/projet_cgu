@echo off
REM Lance l'interface Streamlit (Windows). Double-cliquer ou exécuter depuis le dossier projet_cgu.
cd /d "%~dp0\.."
if exist .venv\Scripts\activate.bat call .venv\Scripts\activate.bat
streamlit run app\app_streamlit.py
