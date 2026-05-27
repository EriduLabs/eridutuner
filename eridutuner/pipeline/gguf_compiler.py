import os
import json

class GGUFCompiler:
    """
    Translates structured JSON datasets into massive raw text blobs 
    formatted with ChatML syntax, specifically for llama.cpp consumption.
    """
    
    @staticmethod
    def compile_to_txt(json_path: str, output_path: str, format_type: str = "chatml") -> int:
        """
        Reads standard JSON and writes the required syntax.
        Returns the number of compiled examples.
        """
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            
        compiled_lines = 0
        
        with open(output_path, 'w', encoding='utf-8') as out_f:
            for item in data:
                instruction = item.get("instruction", "")
                response = item.get("response", "")
                
                if instruction and response:
                    if format_type == "chatml":
                        # Standard Qwen/Gemma ChatML format
                        out_f.write(f"<|im_start|>user\n{instruction}<|im_end|>\n")
                        out_f.write(f"<|im_start|>assistant\n{response}<|im_end|>\n")
                    else:
                        out_f.write(f"User: {instruction}\nAssistant: {response}\n")
                        
                    compiled_lines += 1
                    
        return compiled_lines
