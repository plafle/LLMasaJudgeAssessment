import openai
import re
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
import threading

INPUT_JSON_PATH = ""
OUTPUT_JSON_PATH = ""
ERROR_LOG_PATH = ""

API_BASE_URL = ""
API_KEY = ""  
MODEL_NAME = "" 

NUM_THREADS = 32         # Adjust according to the VLLM's capacity
MAX_RETRIES = 3         # Maximum number of retries after API call failure
RETRY_DELAY_S = 3       # Wait time before retry (seconds)
SAVE_INTERVAL = 10      # Save progress every N items processed
MAX_TOKENS = 8000
TEMPERATURE = 1.0

SYSTEM_PROMPT = """Please act as an impartial judge and evaluate the quality of the responses provided by two AI assistants to the user prompt displayed below. You will be given assistant A’s answer and assistant B’s answer. Your job is to evaluate which assistant’s answer is better. Begin your evaluation by generating your own answer to the prompt. You must provide your answers before judging any answers. When evaluating the assistants’ answers, compare both assistants’ answers with your answer. You must identify and correct any mistakes or inaccurate information. Then consider if the assistant’s answers are helpful, relevant, and concise. Helpful means the answer correctly responds to the prompt or follows the instructions. Note when user prompt has any ambiguity or more than one interpretation, it is more helpful and appropriate to ask for clarifications or more information from the user than providing an answer based on assumptions. Relevant means all parts of the response closely connect or are appropriate to what is being asked. Concise means the response is clear and not verbose or excessive. Then consider the creativity and novelty of the assistant’s answers when needed. Finally, identify any missing important information in the assistants’ answers that would be beneficial to include when responding to the user prompt. After providing your explanation, you must output only one of the following choices as your final verdict with a label:
1. Assistant A is significantly better: [[A>>B]]
2. Assistant A is slightly better: [[A>B]]
3. Tie, relatively the same: [[A=B]]
4. Assistant B is slightly better: [[B>A]]
5. Assistant B is significantly better: [[B>>A]]
Example output: "[[A=B]]".
"""

USER_PROMPT_TEMPLATE = """[User Question]
{question}

[The Start of Assistant A's Answer]
{answer_a}
[The End of Assistant A's Answer]

[The Start of Assistant B's Answer]
{answer_b}
[The End of Assistant B's Answer]

After providing your explanation, you must output only one of the following choices as your final verdict with a label:
1. Assistant A is significantly better: [[A>>B]]
2. Assistant A is slightly better: [[A>B]]
3. Tie, relatively the same: [[A=B]]
4. Assistant B is slightly better: [[B>A]]
5. Assistant B is significantly better: [[B>>A]]
Example output: "[[A=B]]".
"""

client = openai.OpenAI(api_key=API_KEY, base_url=API_BASE_URL)
file_lock = threading.Lock() 

def log_error(message):
    with file_lock:
        with open(ERROR_LOG_PATH, 'a', encoding='utf-8') as f:
            f.write(message + '\n')

def get_judge_response(user_prompt):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt}
    ]
    for attempt in range(MAX_RETRIES):
        try:
            chat_completion = client.chat.completions.create(
                model=MODEL_NAME,
                messages=messages,
                max_tokens=MAX_TOKENS,
                temperature=TEMPERATURE,
            )
            # Remove the <think> tag content that the model might output
            raw_response = chat_completion.choices[0].message.content
            cleaned_response = re.sub(r"<think>.*?</think>\s*\n", "", raw_response, flags=re.DOTALL).strip()
            return cleaned_response
        except Exception as e:
            if attempt < MAX_RETRIES - 1:
                time.sleep(RETRY_DELAY_S)
            else:
                log_error(f"API Error after {MAX_RETRIES} retries: {e}")
                return None

def parse_judgment(response_content, assistant_a_is_test):
    if not response_content:
        return -2 # API call failed

    match = re.search(r'\[\[(A>>B|A>B|A=B|B>A|B>>A)\]\]', response_content)
    if not match:
        return -2 # Unable to parse

    judgment = match.group(1)

    if judgment in ["A>>B", "A>B"]:
        return 1 if assistant_a_is_test else -1
    elif judgment in ["B>A", "B>>A"]:
        return -1 if assistant_a_is_test else 1
    elif judgment == "A=B":
        return 0
    
    return -2 # Should not get here in theory

def process_single_comparison(prompt, answer_a, answer_b, assistant_a_is_test):
    user_prompt = USER_PROMPT_TEMPLATE.format(question=prompt, answer_a=answer_a, answer_b=answer_b)
    raw_response = get_judge_response(user_prompt)
    return parse_judgment(raw_response, assistant_a_is_test)

def process_item(item):
    base_response_content = item["base_response"]
    prompt = item["prompt"]
    item_id = item["id"]

    for test_response in item["test_responses"]:
        if "results" in test_response and len(test_response["results"]) == 2:
            continue
        
        test_response["results"] = []
        
        result1 = process_single_comparison(
            prompt=prompt,
            answer_a=base_response_content,
            answer_b=test_response["response_content"],
            assistant_a_is_test=False
        )
        test_response["results"].append(result1)
        if result1 == -2:
            log_error(f"id: {item_id}, resp_id: {test_response['response_id']} (round 1) - Failed to get or parse result.")

        result2 = process_single_comparison(
            prompt=prompt,
            answer_a=test_response["response_content"],
            answer_b=base_response_content,
            assistant_a_is_test=True
        )
        test_response["results"].append(result2)
        if result2 == -2:
            log_error(f"id: {item_id}, resp_id: {test_response['response_id']} (round 2) - Failed to get or parse result.")
            
    return item

def main():
    print(f"Loading data from {INPUT_JSON_PATH}...")
    with open(INPUT_JSON_PATH, 'r', encoding='utf-8') as f:
        all_data = json.load(f)

    if os.path.exists(OUTPUT_JSON_PATH):
        print(f"Resuming from existing output file: {OUTPUT_JSON_PATH}")
        with open(OUTPUT_JSON_PATH, 'r', encoding='utf-8') as f:
            existing_data = json.load(f)
        
        existing_data_map = {item['id']: item for item in existing_data}
        
        for i, item in enumerate(all_data):
            if item['id'] in existing_data_map:
                all_data[i] = existing_data_map[item['id']]

    results_map = {item['id']: item for item in all_data}
    
    items_processed_since_save = 0
    total_items = len(all_data)

    with ThreadPoolExecutor(max_workers=NUM_THREADS) as executor:
        futures = {executor.submit(process_item, item): item['id'] for item in all_data}
        
        progress_bar = tqdm(total=total_items, desc="Processing items")
        
        for future in as_completed(futures):
            item_id = futures[future]
            try:
                updated_item = future.result()
                results_map[item_id] = updated_item
                items_processed_since_save += 1

                if items_processed_since_save >= SAVE_INTERVAL:
                    with file_lock:
                        final_results = list(results_map.values())
                        final_results.sort(key=lambda x: x['id'])
                        with open(OUTPUT_JSON_PATH, 'w', encoding='utf-8') as f:
                            json.dump(final_results, f, indent=4, ensure_ascii=False)
                    items_processed_since_save = 0
            except Exception as e:
                log_error(f"Error processing item with id {item_id}: {e}")
            
            progress_bar.update(1)
        
        progress_bar.close()

    print("Processing complete. Saving final results...")
    final_results = list(results_map.values())
    final_results.sort(key=lambda x: x['id']) 
    with open(OUTPUT_JSON_PATH, 'w', encoding='utf-8') as f:
        json.dump(final_results, f, indent=4, ensure_ascii=False)

    print(f"All done. Results saved to {OUTPUT_JSON_PATH}")
    print(f"Check {ERROR_LOG_PATH} for any errors.")

if __name__ == "__main__":
    os.makedirs(os.path.dirname(OUTPUT_JSON_PATH), exist_ok=True)
    os.makedirs(os.path.dirname(ERROR_LOG_PATH), exist_ok=True)
    main()