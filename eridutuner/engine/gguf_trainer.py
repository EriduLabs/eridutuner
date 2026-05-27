import os
import subprocess
import json
import threading
from eridutuner.engine.cpp_manager import CppManager

class GGUFTrainer:
    """
    Orchestrates the C++ llama-finetune binary via python subprocess.
    """
    
    @staticmethod
    def start_job(job_id: str, gguf_model_path: str, dataset_txt_path: str, epochs: int = 1, threads: int = 4):
        output_dir = os.path.join(os.getcwd(), "data", "jobs", job_id)
        os.makedirs(output_dir, exist_ok=True)
        lora_out = os.path.join(output_dir, "lora-adapter.bin")
        
        # 1. Get correct binary
        binaries = CppManager.get_binaries()
        finetune_bin = binaries["finetune"]
        
        # 2. Build the exact command required by llama.cpp
        # E.g.: ./llama-finetune --model-base model.gguf --train-data train.txt --lora-out adapter.bin
        cmd = [
            finetune_bin,
            "--model-base", gguf_model_path,
            "--train-data", dataset_txt_path,
            "--lora-out", lora_out,
            "--threads", str(threads),
            "--batch", "1",  # Micro-batching for CPU
            "--grad-acc", "16", # High accumulation for accuracy
            "--lora-r", "4", # Ultra-low rank for CPU speed
            "--epochs", str(epochs)
        ]
        
        _write_status(job_id, output_dir, "RUNNING", {"progress": 0.0, "step": 0})
        
        # 3. Launch subprocess in a daemon thread so it doesn't block the API
        t = threading.Thread(target=GGUFTrainer._monitor_subprocess, args=(cmd, job_id, output_dir, lora_out))
        t.daemon = True
        t.start()
        
    @staticmethod
    def _monitor_subprocess(cmd, job_id, output_dir, lora_out):
        try:
            # We use Popen to read the stdout stream in real time and update our JSON status tracker
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1
            )
            
            step = 0
            for line in process.stdout:
                # Naive parse of llama.cpp output for "sample" or "loss" to update the UI
                if "sample" in line.lower() or "loss" in line.lower():
                    step += 1
                    # Progress is an approximation for UI rendering
                    _write_status(job_id, output_dir, "RUNNING", {"step": step, "progress": min(step, 99.0)})
                    
            process.wait()
            
            if process.returncode == 0:
                _write_status(job_id, output_dir, "SUCCEEDED", {"progress": 100.0, "final_path": lora_out})
            else:
                _write_status(job_id, output_dir, "FAILED", {"error": f"C++ Process Exited with code {process.returncode}"})
                
        except Exception as e:
            _write_status(job_id, output_dir, "FAILED", {"error": str(e)})


def _write_status(job_id: str, output_dir: str, status: str, meta: dict):
    path = os.path.join(output_dir, "status.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump({"status": status, "meta": meta}, f)
