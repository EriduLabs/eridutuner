import os
import sys
import json
import pytest

# Ensure eridutuner is in path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from eridutuner.pipeline.formatter import EriduDataParser

def test_json_list_normalization(tmp_path):
    """Test that a raw JSON list is correctly normalized into instruction/response format."""
    raw_data = [
        {"prompt": "Hello", "completion": "Hi there"},
        {"user": "What is 2+2?", "assistant": "4"}
    ]
    
    file_path = tmp_path / "test.json"
    with open(file_path, "w") as f:
        json.dump(raw_data, f)
        
    normalized = EriduDataParser.parse_file(str(file_path))
    
    assert len(normalized) == 2
    assert normalized[0]["instruction"] == "Hello"
    assert normalized[0]["response"] == "Hi there"
    assert normalized[1]["instruction"] == "What is 2+2?"
    assert normalized[1]["response"] == "4"

def test_invalid_data_rejection(tmp_path):
    """Test that the parser rejects invalid formatting instead of crashing the engine later."""
    raw_data = [{"garbage": 1}]
    
    file_path = tmp_path / "bad.json"
    with open(file_path, "w") as f:
        json.dump(raw_data, f)
        
    with pytest.raises(ValueError, match="Could not find valid instruction/response pairs"):
        EriduDataParser.parse_file(str(file_path))
