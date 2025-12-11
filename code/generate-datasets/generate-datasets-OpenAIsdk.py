import openai
import re
import json
import time
import concurrent.futures
from tqdm import tqdm

INPUT_FILE = ''
OUTPUT_FILE = ''

# API and Model Configuration
API_BASE_URL = "" 
MODEL_NAME = "" 
MODEL_TAG = ""

MAX_TOKENS = 4096
TEMPERATURE = 1.0

MAX_WORKERS = 32  # Adjust based on your server's CPU cores and model load capacity
RETRY_ATTEMPTS = 3 # Maximum retry attempts for a single failed prompt call
RETRY_DELAY_SECONDS = 5 # Wait time in seconds before each retry

def get_openai_client():
    return openai.OpenAI(
        api_key="not-used",
        base_url=API_BASE_URL
    )

def call_qwen_api(client, prompt):
    messages = [{"role": "user", "content": prompt}]
    
    for attempt in range(RETRY_ATTEMPTS):
        try:
            chat_completion = client.chat.completions.create(
                model=MODEL_NAME,
                messages=messages,
                max_tokens=MAX_TOKENS,
                temperature=TEMPERATURE,
            )
            
            # Use regex to remove <think>...</think> tags and content from the model output
            raw_content = chat_completion.choices[0].message.content
            cleaned_content = re.sub(r"<think>.*?</think>\s*\n?", "", raw_content, flags=re.DOTALL).strip()
            return cleaned_content

        except Exception as e:
            print(f"\n[Error] API call failed (Attempt {attempt + 1}/{RETRY_ATTEMPTS}): {e}")
            if attempt < RETRY_ATTEMPTS - 1:
                print(f"Retrying in {RETRY_DELAY_SECONDS} seconds...")
                time.sleep(RETRY_DELAY_SECONDS)
            else:
                print(f"\n[Critical] Failed to process Prompt ID after maximum retries.")
    return None

def process_sample(sample):
    start_time = time.time()
    client = get_openai_client()
    
    prompt_content = sample.get("prompt")
    if not prompt_content:
        print(f"\n[Warning] Prompt for ID: {sample.get('id')} is empty, skipping.")
        return None, 0

    response_content = call_qwen_api(client, prompt_content)
    
    duration = time.time() - start_time
    
    if response_content is not None:
        result = {
            "id": sample["id"],
            "response_content": response_content,
            "model": MODEL_TAG
        }
        return result, duration
    else:
        failed_result = {
            "id": sample["id"],
            "response_content": "ERROR: FAILED_TO_GET_RESPONSE",
            "model": MODEL_TAG
        }
        return failed_result, duration


def main():
    print(f"Loading data from {INPUT_FILE}...")
    try:
        with open(INPUT_FILE, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"[Critical] Input file not found: {INPUT_FILE}")
        return
    except json.JSONDecodeError:
        print(f"[Critical] Input file format error, cannot be parsed as JSON: {INPUT_FILE}")
        return

    print(f"Data loaded successfully, total {len(data)} items.")
    print(f"Starting processing with {MAX_WORKERS} worker threads...")

    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        with tqdm(total=len(data), desc="Processing", unit="item") as pbar:
            future_to_sample = {executor.submit(process_sample, sample): sample for sample in data}
            
            for future in concurrent.futures.as_completed(future_to_sample):
                try:
                    result, duration = future.result()
                    if result:
                        results.append(result)
                    pbar.set_postfix_str(f"Item time: {duration:.2f}s")
                except Exception as exc:
                    sample_id = future_to_sample[future].get('id', 'Unknown ID')
                    print(f'\n[Critical] ID: {sample_id} encountered an exception during processing: {exc}')
                
                pbar.update(1)

    print("\nAll data processing is complete.")

    results.sort(key=lambda x: x['id'])

    print(f"Writing {len(results)} results to {OUTPUT_FILE}...")
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=4)

    print("Task completed!")


if __name__ == "__main__":
    main()