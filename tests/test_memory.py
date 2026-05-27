import os
import sys

# Ensure eridutuner is in path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from eridutuner.engine.memory import ThreadGovernor, MemoryManager

def test_thread_governor_limits():
    """Verify that the governor correctly enforces thread limits without crashing."""
    # Test setting a strict limit
    threads_set = ThreadGovernor.apply_limits(max_threads=2)
    assert threads_set <= 2
    
    # Verify environment variables were securely set
    assert os.environ.get("OMP_NUM_THREADS") == str(threads_set)
    assert os.environ.get("MKL_NUM_THREADS") == str(threads_set)

def test_memory_manager_diagnostics():
    """Verify that memory constraints are properly identified."""
    available_gb = MemoryManager.get_available_ram_gb()
    assert available_gb > 0.0
    
    # If we pass an impossibly large model (e.g. 1000 Billion parameters), it should request checkpointing.
    requires_ckpt = MemoryManager.requires_gradient_checkpointing(model_param_billion=1000.0)
    assert requires_ckpt is True
