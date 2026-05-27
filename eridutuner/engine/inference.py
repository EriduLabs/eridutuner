import torch
import threading

class EriduInference:
    """Local inference engine for testing proprietary tuned models on CPU."""
    
    def __init__(self, base_model: str, adapter_path: str = None):
        from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer
        from peft import PeftModel
        import os
        
        print(f"[EriduTuner] Loading base model: {base_model}...")
        
        is_gguf = base_model.endswith(".gguf")
        
        if is_gguf:
            model_dir = os.path.dirname(base_model)
            model_file = os.path.basename(base_model)
            
            model = AutoModelForCausalLM.from_pretrained(
                model_dir, 
                gguf_file=model_file, 
                torch_dtype=torch.float32,
                device_map="cpu",
                low_cpu_mem_usage=True
            )
            # Use unsloth tokenizer for gguf since it might be missing
            self.tokenizer = AutoTokenizer.from_pretrained("unsloth/gemma-2b-it", token=False)
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
            model = AutoModelForCausalLM.from_pretrained(
                base_model,
                torch_dtype=torch.float32,
                device_map="cpu",
                low_cpu_mem_usage=True
            )
        
        if adapter_path:
            print(f"[EriduTuner] Injecting proprietary LoRA adapter: {adapter_path}...")
            self.model = PeftModel.from_pretrained(model, adapter_path)
        else:
            self.model = model
            
        self.model.eval()
        self.streamer_class = TextIteratorStreamer

    def generate_stream(self, prompt: str, max_new_tokens: int = 128):
        inputs = self.tokenizer(f"User: {prompt}\nAssistant:", return_tensors="pt")
        streamer = self.streamer_class(self.tokenizer, skip_prompt=True, skip_special_tokens=True)
        
        generation_kwargs = dict(
            inputs,
            streamer=streamer,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.9
        )
        
        thread = threading.Thread(target=self.model.generate, kwargs=generation_kwargs)
        thread.start()
        
        for new_text in streamer:
            yield new_text
