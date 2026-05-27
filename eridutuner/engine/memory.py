import torch
import psutil
import os

class ThreadGovernor:
    """
    Proprietary CPU Thread Governor for EriduTuner.
    Ensures the PyTorch training loop does not max out the host system's CPU.
    """
    
    @staticmethod
    def apply_limits(max_threads: int = None):
        """Applies hard limits to PyTorch CPU threading."""
        total_cores = psutil.cpu_count(logical=True)
        if total_cores is None:
            total_cores = 4
            
        if max_threads is None:
            # Default to half the available cores to keep the system responsive
            max_threads = max(1, total_cores // 2)
        else:
            max_threads = min(max_threads, total_cores)
            
        # Set PyTorch thread limits
        torch.set_num_threads(max_threads)
        torch.set_num_interop_threads(max_threads)
        
        # Set environment variables as an extra safeguard for underlying C++ libraries
        os.environ["OMP_NUM_THREADS"] = str(max_threads)
        os.environ["MKL_NUM_THREADS"] = str(max_threads)
        
        print(f"[EriduTuner] Thread Governor applied: Limiting execution to {max_threads} CPU threads (System total: {total_cores}).")
        return max_threads

class MemoryManager:
    """
    RAM diagnostics to determine if gradient checkpointing is needed.
    """
    
    @staticmethod
    def get_available_ram_gb() -> float:
        mem = psutil.virtual_memory()
        return mem.available / (1024 ** 3)
        
    @staticmethod
    def requires_gradient_checkpointing(model_param_billion: float = 2.0) -> bool:
        """
        Estimates if memory is constrained. 
        A 2B model requires ~8GB of RAM for LoRA fine-tuning.
        """
        available_ram = MemoryManager.get_available_ram_gb()
        estimated_required = model_param_billion * 4.0  # Safe upper bound multiplier
        
        if available_ram < estimated_required:
            print(f"[EriduTuner] Memory Warning: Only {available_ram:.1f}GB RAM available. Gradient checkpointing RECOMMENDED.")
            return True
        return False

class RagBuffer:
    """
    Tier 1 & Tier 2 Memory: Zero-dependency local Vector Database using PyTorch cosine similarity.
    """
    def __init__(self, tier: str = "short_term"):
        import json
        self.tier = tier
        self.db_path = f"data/memory/{tier}.json"
        self.db = []
        if os.path.exists(self.db_path):
            try:
                with open(self.db_path, "r", encoding="utf-8") as f:
                    self.db = json.load(f)
            except Exception:
                pass

    def flush_to_mid_term(self):
        """Moves all Short-Term ephemeral logs into Mid-Term working memory."""
        if self.tier != "short_term":
            return
        
        mid_term = RagBuffer(tier="mid_term")
        mid_term.db.extend(self.db)
        
        import json
        with open(mid_term.db_path, "w", encoding="utf-8") as f:
            json.dump(mid_term.db, f, indent=2)
            
        self.db = []
        with open(self.db_path, "w", encoding="utf-8") as f:
            json.dump(self.db, f, indent=2)
        print("[EriduTuner] Tier 1 (Short-Term) memory flushed into Tier 2 (Mid-Term) storage.")

    def _chunk_text(self, text: str, chunk_size: int = 1000, overlap: int = 200):
        """Splits text into overlapping semantic chunks to prevent token overflow."""
        chunks = []
        start = 0
        text_length = len(text)
        
        if text_length <= chunk_size:
            return [text]
            
        while start < text_length:
            end = start + chunk_size
            chunks.append(text[start:end])
            start += (chunk_size - overlap)
            
        return chunks

    def _get_embedding(self, text: str):
        from transformers import AutoTokenizer, AutoModel
        import torch.nn.functional as F
        import torch
        # Load embedding model dynamically
        tokenizer = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
        model = AutoModel.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
        
        inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True)
        with torch.no_grad():
            outputs = model(**inputs)
            
        embeddings = outputs.last_hidden_state.mean(dim=1)
        return F.normalize(embeddings, p=2, dim=1).squeeze().tolist()

    def ingest(self, text: str, source: str = "manual", metadata: dict = None):
        import json
        import uuid
        import time
        
        chunks = self._chunk_text(text)
        metadata = metadata or {}
        
        for i, chunk in enumerate(chunks):
            embedding = self._get_embedding(chunk)
            entry = {
                "id": str(uuid.uuid4()),
                "timestamp": time.time(),
                "source": f"{source} (chunk {i+1}/{len(chunks)})",
                "text": chunk,
                "metadata": metadata,
                "embedding": embedding
            }
            self.db.append(entry)
        
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        with open(self.db_path, "w", encoding="utf-8") as f:
            json.dump(self.db, f, indent=2)
        print(f"[EriduTuner] Ingested {len(chunks)} overlapping chunks into RAG Buffer ({source}).")

    def search(self, query: str, top_k: int = 3, return_metadata: bool = False):
        import torch
        import torch.nn.functional as F
        if not self.db:
            return []
        
        query_emb = torch.tensor(self._get_embedding(query))
        db_embs = torch.tensor([entry["embedding"] for entry in self.db])
        
        similarities = F.cosine_similarity(query_emb.unsqueeze(0), db_embs)
        top_indices = torch.topk(similarities, k=min(top_k, len(self.db))).indices.tolist()
        
        if return_metadata:
            results = [{"text": self.db[i]["text"], "metadata": self.db[i].get("metadata", {}), "source": self.db[i]["source"]} for i in top_indices if similarities[i] > 0.3]
        else:
            results = [self.db[i]["text"] for i in top_indices if similarities[i] > 0.3]
        return results
