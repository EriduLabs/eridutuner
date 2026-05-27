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
