import os
import torch
import json
import threading
import time
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model

class EriduTrainer:
    """
    The PyTorch GGUF Dequantization Engine.
    Loads highly compressed .gguf files directly into PyTorch system memory
    and applies Calculus (Backpropagation) via LoRA entirely on the CPU.
    """
    
    @staticmethod
    def start_job(job_id: str, model_path: str, dataset_path: str, epochs: int = 3, threads: int = 4):
        output_dir = os.path.join(os.getcwd(), "data", "jobs", job_id)
        os.makedirs(output_dir, exist_ok=True)
        
        _write_status(job_id, output_dir, "RUNNING", {"progress": 0.0, "step": "Initializing Dequantization Engine..."})
        
        t = threading.Thread(target=EriduTrainer._training_loop, args=(job_id, output_dir, model_path, dataset_path, epochs, threads))
        t.daemon = True
        t.start()
        
    @staticmethod
    def _training_loop(job_id: str, output_dir: str, model_path: str, dataset_path: str, epochs: int, threads: int):
        try:
            # 1. CPU Thread Governor
            torch.set_num_threads(threads)
            
            # 2. Dynamic GGUF Decompression
            # model_path should be a local file: e.g. "models/gemma-2-2b-it-Q4_K_M.gguf"
            model_dir = os.path.dirname(model_path)
            model_file = os.path.basename(model_path)
            
            # Handle the case where the user passes a non-gguf huggingface repo string
            is_gguf = model_file.endswith(".gguf")
            
            if is_gguf:
                _write_status(job_id, output_dir, "RUNNING", {"progress": 10.0, "step": "Dequantizing GGUF into RAM (This requires high CPU/RAM)..."})
                model = AutoModelForCausalLM.from_pretrained(model_dir, gguf_file=model_file, torch_dtype=torch.float32)
                
                try:
                    tokenizer = AutoTokenizer.from_pretrained(model_dir, gguf_file=model_file)
                except Exception:
                    # Fallback to standard tokenization if the GGUF lacks it
                    tokenizer = AutoTokenizer.from_pretrained("unsloth/gemma-2b-it", token=False)
            else:
                _write_status(job_id, output_dir, "RUNNING", {"progress": 10.0, "step": "Loading standard Safetensors..."})
                model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.float32)
                tokenizer = AutoTokenizer.from_pretrained(model_path)
            
            # Ensure padding token exists
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            
            # 3. PEFT LoRA Injection
            _write_status(job_id, output_dir, "RUNNING", {"progress": 30.0, "step": "Injecting PEFT LoRA Matrices..."})
            config = LoraConfig(
                r=4,
                lora_alpha=8,
                target_modules=["q_proj", "v_proj"],
                lora_dropout=0.05,
                bias="none",
                task_type="CAUSAL_LM"
            )
            model = get_peft_model(model, config)
            
            # 4. Standard PyTorch Training Loop
            _write_status(job_id, output_dir, "RUNNING", {"progress": 50.0, "step": "Calculating Backpropagation Gradients..."})
            
            optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
            
            with open(dataset_path, "r", encoding="utf-8") as f:
                dataset = json.load(f)
                
            total_steps = len(dataset) * epochs
            current_step = 0
            
            model.train()
            for epoch in range(epochs):
                for item in dataset:
                    text = f"User: {item.get('instruction', '')}\nAssistant: {item.get('response', '')}"
                    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
                    
                    # We need to mask the prompt part so loss is only computed on the response
                    prompt_text = f"User: {item.get('instruction', '')}\nAssistant: "
                    prompt_len = len(tokenizer(prompt_text, return_tensors="pt")["input_ids"][0])
                    
                    labels = inputs["input_ids"].clone()
                    labels[0, :prompt_len] = -100 # Mask prompt in loss calculation
                    
                    # Forward Pass
                    outputs = model(**inputs, labels=labels)
                    loss = outputs.loss
                    
                    # Backward Pass
                    loss.backward()
                    optimizer.step()
                    optimizer.zero_grad()
                    
                    current_step += 1
                    # Map progress from 50% to 99%
                    progress = 50.0 + (49.0 * (current_step / total_steps))
                    _write_status(job_id, output_dir, "RUNNING", {"progress": progress, "step": f"Epoch {epoch+1} - Loss: {loss.item():.4f}"})
                    
            # 5. Save Adapter
            model.save_pretrained(os.path.join(output_dir, "lora_adapter"))
            
            _write_status(job_id, output_dir, "SUCCEEDED", {"progress": 100.0, "final_path": os.path.join(output_dir, "lora_adapter")})
            
        except Exception as e:
            _write_status(job_id, output_dir, "FAILED", {"error": str(e)})

def _write_status(job_id: str, output_dir: str, status: str, meta: dict):
    path = os.path.join(output_dir, "status.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump({"status": status, "meta": meta}, f)
