#!/bin/bash
echo "=============================================================="
echo "                 EriduTuner Engine Installer (Linux/macOS)    "
echo "=============================================================="
echo ""

# Automatically switch to the root project directory
cd "$(dirname "$0")/.."

# Check for Python
if ! command -v python3 &> /dev/null
then
    echo "[ERROR] python3 could not be found. Please install Python 3.10+."
    exit 1
fi

# Create Virtual Environment
if [ ! -d "venv" ]; then
    echo "[1/3] Creating isolated Python environment..."
    python3 -m venv venv
fi

# Activate the environment
source venv/bin/activate

# Install Dependencies
echo "[2/3] Installing EriduTuner Engine requirements..."
python3 -m pip install --upgrade pip > /dev/null 2>&1
pip install -r requirements.txt

# Expose CLI alias
echo "[3/3] Setting up Headless CLI wrapper..."
echo '#!/bin/bash' > eridu
echo 'source "$(dirname "$0")/venv/bin/activate"' >> eridu
echo 'python -m eridutuner.cli "$@"' >> eridu
chmod +x eridu

echo "=============================================================="
echo "Installation Complete!"
echo "You can now run './eridu' from the root directory."
echo "Try running: ./eridu --help"
echo "=============================================================="
