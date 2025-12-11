import openai
import re
import json
import os
import time
from tqdm import tqdm

INPUT_JSON_PATH = ""
OUTPUT_JSON_PATH = ""
ERROR_LOG_PATH = ""

API_BASE_URL = "" 
API_KEY = "" 
MODEL_NAME = "" 

MAX_TOKENS = 8000
RETRY_ATTEMPTS = 3 
RETRY_DELAY = 5    

SAVE_INTERVAL = 3  

SYSTEM_PROMPT = """Please act as an impartial judge and evaluate the quality of the responses provided by four AI assistants to the user question displayed below. You should choose the assistant that follows the user's instructions and answers the user's question better. Your evaluation should consider factors such as the helpfulness, relevance, accuracy, depth, creativity, and level of detail of their responses. Avoid any position biases and ensure that the order in which the responses were presented does not influence your decision. Do not allow the length of the responses to influence your evaluation. Do not favor certain names of the assistants. Be as objective as possible. After providing your explanation, output your final verdict by strictly following this format: "[[A]]" if assistant A is the best, "[[B]]" if assistant B is the best, "[[C]]" if assistant C is the best, "[[D]]" if assistant D is the best. You must make one choice."""

USER_PROMPT_TEMPLATE = """[User Question]
{question}

[The Start of Assistant A's Answer]
{answer_a}
[The End of Assistant A's Answer]

[The Start of Assistant B's Answer]
{answer_b}
[The End of Assistant B's Answer]

[The Start of Assistant C's Answer]
{answer_c}
[The End of Assistant C's Answer]

[The Start of Assistant D's Answer]
{answer_d}
[The End of Assistant D's Answer]

Remember to output "[[A]]" or "[[B]]" or "[[C]]" or "[[D]]" after providing your explanation. Output "[[A]]" if assistant A is the best, "[[B]]" if assistant B is the best, "[[C]]" if assistant C is the best, "[[D]]" if assistant D is the best. You must make one choice."""


def log_error(message, file_path):
    try:
        with open(file_path, 'a', encoding='utf-8') as f:
            f.write(f"{message}\n")
    except Exception as e:
        print(f"Failed to write to error log: {e}")

def parse_model_output(output_text):
    match = re.search(r"\[\[([A-D])\]\]", output_text)
    if match:
        choice = match.group(1)
        return {"A": 1, "B": 2, "C": 3, "D": 4}.get(choice, -1)
    return -1

def save_results(results_list, file_path):
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    sorted_results = sorted(results_list, key=lambda x: x['id'])
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(sorted_results, f, indent=4, ensure_ascii=False)

def main():
    print("--- Starting task processing ---")

    try:
        client = openai.OpenAI(
            api_key=API_KEY,
            base_url=API_BASE_URL,
        )
    except Exception as e:
        print(f"Failed to initialize OpenAI client: {e}")
        return

    try:
        with open(INPUT_JSON_PATH, 'r', encoding='utf-8') as f:
            all_tasks = json.load(f)
        print(f"Successfully loaded {len(all_tasks)} tasks.")
    except FileNotFoundError:
        print(f"Error: Input file not found at {INPUT_JSON_PATH}")
        return
    except json.JSONDecodeError:
        print(f"Error: Input file {INPUT_JSON_PATH} is not in valid JSON format.")
        return

    results = []
    processed_ids = set()
    if os.path.exists(OUTPUT_JSON_PATH):
        try:
            with open(OUTPUT_JSON_PATH, 'r', encoding='utf-8') as f:
                results = json.load(f)
                processed_ids = {item['id'] for item in results}
            print(f"Found and loaded {len(results)} historical results. These tasks will be skipped.")
        except (json.JSONDecodeError, TypeError):
             print(f"Warning: Output file {OUTPUT_JSON_PATH} exists but is malformed, will start over.")
             results = []
             processed_ids = set()

    os.makedirs(os.path.dirname(ERROR_LOG_PATH), exist_ok=True)
    
    pbar = tqdm(all_tasks, desc="Evaluation Progress")
    
    processed_count_since_last_save = 0

    for task in pbar:
        task_id = task.get('id', 'N/A')

        if task_id in processed_ids:
            continue

        user_prompt = USER_PROMPT_TEMPLATE.format(
            question=task['prompt'],
            answer_a=task['response1'],
            answer_b=task['response2'],
            answer_c=task['response3'],
            answer_d=task['response4']
        )

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt}
        ]

        model_output = None
        for attempt in range(RETRY_ATTEMPTS):
            try:
                chat_completion = client.chat.completions.create(
                    model=MODEL_NAME,
                    messages=messages,
                    max_tokens=MAX_TOKENS,
                )
                model_output = chat_completion.choices[0].message.content
                break
            except Exception as e:
                error_msg = f"ID {task_id} model call failed (attempt {attempt + 1}/{RETRY_ATTEMPTS}): {e}"
                print(error_msg)
                log_error(error_msg, ERROR_LOG_PATH)
                if attempt < RETRY_ATTEMPTS - 1:
                    time.sleep(RETRY_DELAY)
        
        result_item = task.copy()
        if model_output:
            # Remove potential <think> content from the model
            cleaned_output = re.sub(r"<think>.*?</think>\s*\n", "", model_output, flags=re.DOTALL).strip()
            
            parsed_result = parse_model_output(cleaned_output)
            if parsed_result == -1:
                error_msg = f"ID {task_id} failed to parse result from model output. Raw output: '{cleaned_output}'"
                print(error_msg)
                log_error(error_msg, ERROR_LOG_PATH)
            result_item['result'] = parsed_result
        else:
            result_item['result'] = -1
        
        results.append(result_item)
        processed_count_since_last_save += 1

        if processed_count_since_last_save >= SAVE_INTERVAL:
            pbar.set_description(f"Saving... (ID: {task_id})")
            save_results(results, OUTPUT_JSON_PATH)
            processed_count_since_last_save = 0
            pbar.set_description("Evaluation Progress")

    print("\n--- All tasks processed, performing final save ---")
    save_results(results, OUTPUT_JSON_PATH)
    print(f"Task complete! Results saved to: {OUTPUT_JSON_PATH}")
    print(f"Error logs have been recorded to: {ERROR_LOG_PATH}")


if __name__ == "__main__":
    main()