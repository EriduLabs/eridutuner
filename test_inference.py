import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

def test_model():
    print("[EriduTuner Interrogation] Locating latest LoRA adapter...")
    jobs_dir = os.path.join("data", "jobs")
    latest_job = max([os.path.join(jobs_dir, d) for d in os.listdir(jobs_dir)], key=os.path.getmtime)
    lora_path = os.path.join(latest_job, "lora_adapter")
    
    if not os.path.exists(lora_path):
        print(f"ERROR: No LoRA adapter found in {lora_path}")
        return

    print(f"[EriduTuner Interrogation] Dequantizing base GGUF model into PyTorch RAM...")
    model_dir = "models"
    model_file = "gemma-2-2b-it-Q4_K_M.gguf"
    
    model = AutoModelForCausalLM.from_pretrained(model_dir, gguf_file=model_file, torch_dtype=torch.float32)
    tokenizer = AutoTokenizer.from_pretrained("unsloth/gemma-2b-it", token=False)
    
    print(f"[EriduTuner Interrogation] Fusing LoRA brain patch...")
    model = PeftModel.from_pretrained(model, lora_path)
    
    prompt = "User: What is EriduTuner?\nAssistant:"
    inputs = tokenizer(prompt, return_tensors="pt")
    
    print("\n[EriduTuner Interrogation] Executing Inference...")
    outputs = model.generate(**inputs, max_new_tokens=40)
    
    print("\n================ AI RESPONSE ================")
    print(tokenizer.decode(outputs[0], skip_special_tokens=True))
    print("=============================================\n")

if __name__ == "__main__":
    test_model()
