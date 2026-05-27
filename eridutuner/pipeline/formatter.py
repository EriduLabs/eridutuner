import os
import json
import pandas as pd
from typing import List, Dict, Any

class EriduDataParser:
    """
    Proprietary Data Pipeline for EriduTuner.
    Normalizes datasets into a unified format for local CPU training.
    """
    
    @staticmethod
    def parse_file(file_path: str) -> List[Dict[str, Any]]:
        """Reads CSV, JSON, or JSONL and returns a standardized list of dicts."""
        _, ext = os.path.splitext(file_path)
        ext = ext.lower()
        
        try:
            if ext == '.csv':
                df = pd.read_csv(file_path)
                return EriduDataParser._normalize_dataframe(df)
            elif ext == '.json':
                with open(file_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    if isinstance(data, list):
                        return EriduDataParser._normalize_list(data)
                    else:
                        raise ValueError("JSON file must contain a list of objects.")
            elif ext == '.jsonl':
                data = []
                with open(file_path, 'r', encoding='utf-8') as f:
                    for line in f:
                        if line.strip():
                            data.append(json.loads(line))
                return EriduDataParser._normalize_list(data)
            else:
                raise ValueError(f"Unsupported file extension: {ext}")
        except Exception as e:
            raise RuntimeError(f"Failed to parse dataset {file_path}: {str(e)}")

    @staticmethod
    def _normalize_dataframe(df: pd.DataFrame) -> List[Dict[str, Any]]:
        """Converts arbitrary column names to standard instruction/response format."""
        records = df.to_dict(orient='records')
        return EriduDataParser._normalize_list(records)

    @staticmethod
    def _normalize_list(data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        normalized = []
        for row in data:
            # Try to find standard keys
            instruction = row.get("instruction", row.get("text_input", row.get("prompt", row.get("user", ""))))
            response = row.get("response", row.get("output", row.get("completion", row.get("assistant", ""))))
            
            # If standard keys aren't found, try first two values
            if not instruction and not response:
                values = list(row.values())
                if len(values) >= 2:
                    instruction = str(values[0])
                    response = str(values[1])
            
            if instruction and response:
                normalized.append({
                    "instruction": str(instruction),
                    "response": str(response)
                })
        
        if not normalized:
            raise ValueError("Could not find valid instruction/response pairs in the dataset.")
            
        return normalized
