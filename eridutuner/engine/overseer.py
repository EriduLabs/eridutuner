import os
import sys

class GemmaSysadmin:
    """
    Tier 3 / Overseer: Zero-cost local Copilot powered by Gemma.
    """
    def __init__(self, model_path: str = "models/gemma-2-2b-it-Q4_K_M.gguf", user_context: dict = None):
        self.model_path = model_path
        self.user_context = user_context
        
    def get_state(self):
        import os
        # Find active LoRA
        lora_path = "None"
        jobs_dir = os.path.join(os.getcwd(), "data", "jobs")
        if os.path.exists(jobs_dir) and os.listdir(jobs_dir):
            latest_job = max([os.path.join(jobs_dir, d) for d in os.listdir(jobs_dir)], key=os.path.getmtime)
            if os.path.exists(os.path.join(latest_job, "lora_adapter")):
                lora_path = os.path.join(latest_job, "lora_adapter")
        
        return {
            "model": self.model_path,
            "active_adapter": lora_path,
            "authenticated_user": self.user_context.get("username") if self.user_context else "Anonymous"
        }
        
    def ask(self, query: str):
        from eridutuner.engine.inference import EriduInference
        from eridutuner.engine.memory import RagBuffer
        import logging
        logging.getLogger("transformers").setLevel(logging.ERROR)
        
        print("[EriduTuner Overseer] Accessing RAG Buffer for context...")
        rag = RagBuffer()
        context_docs = rag.search(query)
        context_str = "\n".join(context_docs) if context_docs else "No relevant memory found."
        
        sys_state = self.get_state()
        state_str = f"System State: User={sys_state['authenticated_user']} | Base={sys_state['model']} | Adapter={sys_state['active_adapter']}"
        
        prompt = f"""You are the EriduLabs Sysadmin, a local AI managing a proprietary cognitive architecture.
{state_str}

Context from Memory Buffer:
{context_str}

User Query: {query}
"""
        print("[EriduTuner Overseer] Booting local Gemma Engine...\n")
        
        # Check for latest LoRA adapter
        lora_path = None
        jobs_dir = os.path.join(os.getcwd(), "data", "jobs")
        if os.path.exists(jobs_dir) and os.listdir(jobs_dir):
            latest_job = max([os.path.join(jobs_dir, d) for d in os.listdir(jobs_dir)], key=os.path.getmtime)
            potential_lora = os.path.join(latest_job, "lora_adapter")
            if os.path.exists(potential_lora):
                lora_path = potential_lora
                
        # Load the local model and adapter
        engine = EriduInference(base_model=self.model_path, adapter_path=lora_path) 
        
        print("================ GEMMA SYSADMIN ================")
        for token in engine.generate_stream(prompt, max_new_tokens=256):
            sys.stdout.write(token)
            sys.stdout.flush()
        print("\n================================================\n")
