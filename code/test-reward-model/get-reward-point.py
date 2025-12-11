import os
import json
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from tqdm import tqdm
import traceback

INPUT_FILE_PATH = ""
OUTPUT_FILE_PATH = ""
ERROR_LOG_PATH = ""

MODEL_PATH = "" # Your reward model path here

ERROR_POINT_VALUE = 114514


def main():
    print("--- Starting Reward Model scoring script ---")

    os.makedirs(os.path.dirname(OUTPUT_FILE_PATH), exist_ok=True)
    os.makedirs(os.path.dirname(ERROR_LOG_PATH), exist_ok=True)
    
    print(f"Loading model from '{MODEL_PATH}'...")
    try:
        os.environ["TRANSFORMERS_NO_TORCHVISION"] = "1"
        
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = (
            torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported())
            else (torch.float16 if device == "cuda" else torch.float32)
        )

        model = AutoModelForSequenceClassification.from_pretrained(
            MODEL_PATH,
            torch_dtype=dtype,
            device_map="auto" if device == "cuda" else None,
            trust_remote_code=True,
        )
        tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, use_fast=True)
        print(f"Model loaded successfully! Device: {device}, Data type: {dtype}")

    except Exception as e:
        print(f"Error: Failed to load the model. Please check the path and dependencies.")
        print(f"Detailed error: {e}")
        return

    print(f"Loading data from '{INPUT_FILE_PATH}'...")
    try:
        with open(INPUT_FILE_PATH, 'r', encoding='utf-8') as f:
            dataset = json.load(f)
    except FileNotFoundError:
        print(f"Error: Input file '{INPUT_FILE_PATH}' not found.")
        return
    except json.JSONDecodeError:
        print(f"Error: Failed to parse JSON data in '{INPUT_FILE_PATH}'.")
        return

    error_log_entries = []
    print("Starting to process data samples...")

    for sample in tqdm(dataset, desc="Scoring progress"):
        prompt_text = sample.get("prompt", "")
        
        for response_item in sample.get("responses", []):
            try:
                response_text = response_item.get("content", "")
                
                messages = [
                    {"role": "user", "content": prompt_text},
                    {"role": "assistant", "content": response_text},
                ]
                
                input_ids = tokenizer.apply_chat_template(
                    messages,
                    return_tensors="pt"
                ).to(device)

                with torch.no_grad():
                    outputs = model(input_ids)

                score = getattr(outputs, "score", None)
                if score is not None:
                    point_value = score.item()
                    response_item["point"] = f"{point_value:.4f}"
                else:
                    raise ValueError("The model's output does not contain the 'score' attribute.")

            except Exception as e:
                response_item["point"] = ERROR_POINT_VALUE
                error_info = (
                    f"Entry ID: {sample.get('id')}, Response ID: {response_item.get('response_id')}\n"
                    f"Error message: {e}\n"
                    f"------\n"
                )
                error_log_entries.append(error_info)

    print(f"Saving scoring results to '{OUTPUT_FILE_PATH}'...")
    with open(OUTPUT_FILE_PATH, 'w', encoding='utf-8') as f:
        json.dump(dataset, f, indent=4, ensure_ascii=False)

    if error_log_entries:
        print(f"Errors occurred during processing, saving log to '{ERROR_LOG_PATH}'...")
        with open(ERROR_LOG_PATH, 'w', encoding='utf-8') as f:
            f.writelines(error_log_entries)
    
    print("--- Script execution finished ---")

if __name__ == "__main__":
    main()