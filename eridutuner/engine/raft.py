import os
import json

class RaftOrchestrator:
    """
    Retrieval-Augmented Fine-Tuning (RAFT) Compiler.
    Distills the RAG Buffer into an overarching training dataset for the CPU loop.
    """
    @staticmethod
    def consolidate(agent_target: str):
        from eridutuner.engine.memory import RagBuffer
        from eridutuner.engine.trainer import EriduTrainer
        import uuid
        
        print(f"[RAFT Compiler] Initiating Parametric Consolidation for {agent_target}...")
        rag = RagBuffer()
        if not rag.db:
            print("[RAFT Compiler] RAG Buffer is empty. Nothing to consolidate.")
            return
            
        dataset = []
        for entry in rag.db:
            dataset.append({
                "instruction": f"Recall system constraint or context for {agent_target}.",
                "response": entry["text"]
            })
            
        dataset_path = f"data/memory/{agent_target}_raft.json"
        with open(dataset_path, "w", encoding="utf-8") as f:
            json.dump(dataset, f, indent=4)
            
        print(f"[RAFT Compiler] Staged {len(dataset)} memories into RAFT format: {dataset_path}")
        print("[RAFT Compiler] Triggering Background Weight Tuning (Deep Sleep)...")
        
        job_id = str(uuid.uuid4())
        model_path = "models/gemma-2-2b-it-Q4_K_M.gguf"
        # Run deep sleep (50 epochs)
        EriduTrainer.start_job(job_id, model_path, dataset_path, epochs=50, threads=4)
        print(f"[RAFT Compiler] Sleep Cycle Active (Job {job_id}). Weights are updating in the background.")
