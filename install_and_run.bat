@echo off
echo ==============================================================
echo                 EriduTuner Engine Installer
echo ==============================================================
echo.

:: Check if Python is installed
python --version >nul 2>&1
IF %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Python is not installed or not in PATH. Please install Python 3.10+ and try again.
    pause
    exit /b
)

:: Create Virtual Environment if it doesn't exist
if not exist "venv\" (
    echo [1/3] Creating isolated Python environment...
    python -m venv venv
)

:: Activate the environment
call venv\Scripts\activate

:: Install Dependencies
echo [2/3] Installing EriduTuner Engine requirements (this may take a minute)...
pip install --upgrade pip >nul 2>&1
pip install -r requirements.txt

:: Start the Engine
echo [3/3] Booting EriduTuner Engine...
echo ==============================================================
echo Dashboard will be available at: http://localhost:8000
echo ==============================================================
python start_eridu.py

pause
