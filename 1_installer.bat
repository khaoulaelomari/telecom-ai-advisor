@echo off
cd /d "%~dp0"
py -m venv .venv || python -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install -r requirements.txt || goto erreur
if not exist .env copy .env.example .env
.venv\Scripts\python indexer.py || goto erreur
echo.
echo INSTALLATION TERMINEE
pause
exit /b 0
:erreur
echo.
echo ERREUR : faites une capture de cette fenetre.
pause
exit /b 1
