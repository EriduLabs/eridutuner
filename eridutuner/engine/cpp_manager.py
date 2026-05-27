import os
import platform
import urllib.request
import zipfile
import tarfile
import stat

class CppManager:
    """
    Autonomously downloads the correct pre-compiled llama.cpp binaries 
    for the host's Operating System and Architecture (with AVX2 acceleration if available).
    """
    
    BASE_DIR = os.path.join(os.getcwd(), "bin")
    
    # Official llama.cpp release tags (Using a stable recent release)
    RELEASE_TAG = "b9360"
    REPO_URL = f"https://github.com/ggerganov/llama.cpp/releases/download/{RELEASE_TAG}"
    
    @staticmethod
    def get_binaries() -> dict:
        os.makedirs(CppManager.BASE_DIR, exist_ok=True)
        
        system = platform.system().lower()
        machine = platform.machine().lower()
        
        # Determine the correct asset based on OS
        if system == "windows":
            # Using standard Windows CPU binaries
            asset = f"llama-{CppManager.RELEASE_TAG}-bin-win-cpu-x64.zip"
            finetune_bin = "llama-finetune.exe"
            export_bin = "llama-export-lora.exe"
        elif system == "darwin":
            # macOS uses Metal natively in the universal binaries
            if machine == "arm64":
                asset = f"llama-{CppManager.RELEASE_TAG}-bin-macos-arm64.zip"
            else:
                asset = f"llama-{CppManager.RELEASE_TAG}-bin-macos-x64.zip"
            finetune_bin = "llama-finetune"
            export_bin = "llama-export-lora"
        elif system == "linux":
            # Linux binaries
            asset = f"llama-{CppManager.RELEASE_TAG}-bin-ubuntu-x64.zip"
            finetune_bin = "llama-finetune"
            export_bin = "llama-export-lora"
        else:
            raise RuntimeError(f"Unsupported OS for autonomous binary provisioning: {system}")
            
        finetune_path = os.path.join(CppManager.BASE_DIR, finetune_bin)
        export_path = os.path.join(CppManager.BASE_DIR, export_bin)
        
        # Download and extract if not present
        if not os.path.exists(finetune_path):
            download_url = f"{CppManager.REPO_URL}/{asset}"
            zip_path = os.path.join(CppManager.BASE_DIR, asset)
            
            print(f"[EriduTuner] Provisioning AVX-Accelerated C++ Engine for {system}...")
            urllib.request.urlretrieve(download_url, zip_path)
            
            print(f"[EriduTuner] Extracting binaries...")
            if asset.endswith(".zip"):
                with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                    zip_ref.extractall(CppManager.BASE_DIR)
            elif asset.endswith(".tar.gz"):
                with tarfile.open(zip_path, 'r:gz') as tar_ref:
                    tar_ref.extractall(CppManager.BASE_DIR)
                    
            os.remove(zip_path)
            
            # Make Linux/Mac binaries executable
            if system in ["darwin", "linux"]:
                for bin_file in [finetune_path, export_path]:
                    if os.path.exists(bin_file):
                        st = os.stat(bin_file)
                        os.chmod(bin_file, st.st_mode | stat.S_IEXEC)
                        
        return {"finetune": finetune_path, "export": export_path}
