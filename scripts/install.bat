@echo off
echo ==============================================================
echo                 EriduTuner Engine Installer (Windows)
echo ==============================================================
echo.

:: Automatically switch to the root project directory
cd /d "%~dp0\.."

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
python -m pip install --upgrade pip >nul 2>&1
pip install -r requirements.txt

:: Create batch wrapper for the CLI
echo [3/3] Setting up Headless CLI...
echo @echo off > eridu.bat
echo call "%%~dp0venv\Scripts\activate" >> eridu.bat
echo python -m eridutuner.cli %%* >> eridu.bat

echo ==============================================================
echo Installation Complete!
echo You can now run '.\eridu' from the root directory.
echo Try running: .\eridu --help
echo ==============================================================

pause
