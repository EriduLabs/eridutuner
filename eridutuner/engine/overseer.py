import os
import sys

class GemmaSysadmin:
    """
    Tier 3 / Overseer: Zero-cost local Copilot powered by Gemma.
    """
    def __init__(self, model_path: str = "models/gemma-2-2b-it-Q4_K_M.gguf"):
        self.model_path = model_path
        
    def ask(self, query: str):
        from eridutuner.engine.inference import EriduInference
        from eridutuner.engine.memory import RagBuffer
        import logging
        logging.getLogger("transformers").setLevel(logging.ERROR)
        
        print("[EriduTuner Overseer] Accessing RAG Buffer for context...")
        rag = RagBuffer()
        context_docs = rag.search(query)
        context_str = "\n".join(context_docs) if context_docs else "No relevant memory found."
        
        prompt = f"""You are the EriduLabs Sysadmin, a local AI managing a proprietary cognitive architecture.
Context from Memory Buffer:
{context_str}

User Query: {query}
"""
        print("[EriduTuner Overseer] Booting local Gemma Engine...\n")
        # Load the base model without the LoRA adapter so the sysadmin is pristine
        engine = EriduInference(base_model="unsloth/gemma-2b-it") 
        
        print("================ GEMMA SYSADMIN ================")
        for token in engine.generate_stream(prompt, max_new_tokens=256):
            sys.stdout.write(token)
            sys.stdout.flush()
        print("\n================================================\n")
