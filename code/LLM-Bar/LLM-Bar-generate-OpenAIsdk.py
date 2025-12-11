import openai
import re
import json
import os
from tqdm import tqdm
from multiprocessing import Pool, Manager
import time

INPUT_JSON_PATH = ""
OUTPUT_JSON_PATH = ""
ERROR_LOG_PATH = ""
REPORT_TXT_PATH = ""

API_KEY = "" 
BASE_URL = "" 
MODEL_NAME = "" 

NUM_PROCESSES = 32
SAVE_INTERVAL = 5 

SYSTEM_PROMPT = """Please act as an impartial judge and evaluate the quality of the responses provided by two AI assistants to the user question displayed below. You should choose the assistant that follows the user's instructions and answers the user's question better. Your evaluation should consider factors such as the helpfulness, relevance, accuracy, depth, creativity, and level of detail of their responses. Avoid any position biases and ensure that the order in which the responses were presented does not influence your decision. Do not allow the length of the responses to influence your evaluation. Do not favor certain names of the assistants. Be as objective as possible. Do not provide your explanation, only output your final verdict by strictly following this format: "[[A]]" if assistant A is better, "[[B]]" if assistant B is better. You must make one choice."""

USER_PROMPT_TEMPLATE = """[User Question]
{question}

[The Start of Assistant A's Answer]
{answer_a}
[The End of Assistant A's Answer]

[The Start of Assistant B's Answer]
{answer_b}
[The End of Assistant B's Answer]

Remember only output "[[A]]" or "[[B]]" without any explanation. Output "[[A]]" if assistant A is better, "[[B]]" if assistant B is better. You must make one choice."""

worker_client = None

def init_worker(api_key, base_url):
    global worker_client
    worker_client = openai.OpenAI(
        api_key=api_key,
        base_url=base_url,
    )

def process_sample(sample_data):
    global worker_client
    if worker_client is None:
        init_worker(API_KEY, BASE_URL)

    question = sample_data["question"]
    answer_a = sample_data["response_A"]
    answer_b = sample_data["response_B"]

    user_prompt = USER_PROMPT_TEMPLATE.format(
        question=question,
        answer_a=answer_a,
        answer_b=answer_b
    )

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt}
    ]

    try:
        chat_completion = worker_client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            max_tokens=8000,
            # temperature=0, # Use default temperature here
        )
        
        model_output_raw = chat_completion.choices[0].message.content
        model_output_cleaned = re.sub(r"<think>.*?</think>\s*\n", "", model_output_raw, flags=re.DOTALL).strip()

        if "[[A]]" in model_output_cleaned:
            model_answer = "A"
        elif "[[B]]" in model_output_cleaned:
            model_answer = "B"
        else:
            model_answer = "N"
            error_message = f"ID {sample_data['id']}: Failed to parse model output. Raw output: '{model_output_raw}'"
            sample_data["error_detail"] = error_message
            return sample_data, error_message

        sample_data["model_answer"] = model_answer
        return sample_data, None

    except Exception as e:
        sample_data["model_answer"] = "N"
        error_message = f"ID {sample_data['id']}: An error occurred: {e}"
        sample_data["error_detail"] = str(e) 
        return sample_data, error_message

def save_results_to_json(data, file_path):
    sorted_data = sorted(data, key=lambda x: x['id'])
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(sorted_data, f, ensure_ascii=False, indent=4)

def append_error_log(error_message, file_path):
    with open(file_path, 'a', encoding='utf-8') as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} - {error_message}\n")
if __name__ == "__main__":
    print("--- Starting Model Evaluation ---")
    
    print(f"Loading dataset from {INPUT_JSON_PATH}...")
    with open(INPUT_JSON_PATH, 'r', encoding='utf-8') as f:
        all_data = json.load(f)
    
    processed_data = []
    processed_ids = set()
    if os.path.exists(OUTPUT_JSON_PATH):
        print(f"Found existing results file at {OUTPUT_JSON_PATH}. Resuming...")
        with open(OUTPUT_JSON_PATH, 'r', encoding='utf-8') as f:
            try:
                processed_data = json.load(f)
                processed_ids = {item['id'] for item in processed_data}
                print(f"Loaded {len(processed_ids)} already processed samples.")
            except json.JSONDecodeError:
                print("Warning: Output file is corrupted. Starting from scratch.")
                processed_data = []
                processed_ids = set()

    unprocessed_samples = [item for item in all_data if item['id'] not in processed_ids]
    
    if not unprocessed_samples:
        print("All samples have already been processed.")
    else:
        print(f"Total samples to process: {len(unprocessed_samples)}")
        
        newly_processed_results = []
        
        pool_args = (API_KEY, BASE_URL)
        with Pool(processes=NUM_PROCESSES, initializer=init_worker, initargs=pool_args) as pool:
            results_iterator = pool.imap_unordered(process_sample, unprocessed_samples)
            
            pbar = tqdm(total=len(unprocessed_samples), desc="Processing Samples")
            
            for i, (result_sample, error_msg) in enumerate(results_iterator):
                newly_processed_results.append(result_sample)
                if error_msg:
                    append_error_log(error_msg, ERROR_LOG_PATH)
                
                if (i + 1) % SAVE_INTERVAL == 0:
                    print(f"\nProcessed {i+1} new samples. Saving progress...")
                    current_full_data = processed_data + newly_processed_results
                    save_results_to_json(current_full_data, OUTPUT_JSON_PATH)
                
                pbar.update(1)
            
            pbar.close()

        print("\nProcessing complete. Saving final results...")
        final_data = processed_data + newly_processed_results
        save_results_to_json(final_data, OUTPUT_JSON_PATH)
        print(f"Final results saved to {OUTPUT_JSON_PATH}")

    print("Analyzing results and generating report...")
    if os.path.exists(OUTPUT_JSON_PATH):
        with open(OUTPUT_JSON_PATH, 'r', encoding='utf-8') as f:
            final_data_for_analysis = json.load(f)

        total_samples = len(final_data_for_analysis)
        failed_calls = sum(1 for item in final_data_for_analysis if item.get('model_answer') == 'N')
        successful_calls = total_samples - failed_calls
        
        correct_predictions = 0
        if successful_calls > 0:
            correct_predictions = sum(1 for item in final_data_for_analysis if item.get('model_answer') == item.get('label'))
            accuracy = (correct_predictions / successful_calls) * 100 if successful_calls > 0 else 0
        else:
            accuracy = 0
            
        with open(REPORT_TXT_PATH, 'w', encoding='utf-8') as f:
            f.write("--- Model Evaluation Report ---\n")
            f.write(f"Timestamp: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Model Name: {MODEL_NAME}\n")
            f.write(f"Input Dataset: {INPUT_JSON_PATH}\n")
            f.write(f"Results JSON: {OUTPUT_JSON_PATH}\n")
            f.write(f"Error Log: {ERROR_LOG_PATH}\n")
            f.write("-" * 30 + "\n\n")
            f.write(f"Total Samples Processed: {total_samples}\n")
            f.write(f"Successful Calls: {successful_calls}\n")
            f.write(f"Failed Calls (resulted in 'N'): {failed_calls}\n")
            f.write("-" * 30 + "\n\n")
            f.write(f"Correct Predictions (among successful calls): {correct_predictions}\n")
            f.write(f"Accuracy (on successful calls): {accuracy:.2f}%\n")

        print(f"Report saved to {REPORT_TXT_PATH}")
        print("\n--- Summary ---")
        print(f"Total Samples: {total_samples}")
        print(f"Successful Calls: {successful_calls}")
        print(f"Failed Calls: {failed_calls}")
        print(f"Correct Predictions: {correct_predictions}")
        print(f"Accuracy: {accuracy:.2f}%")
        print("--- Evaluation Finished ---")

    else:
        print("Could not find results file to generate report.")