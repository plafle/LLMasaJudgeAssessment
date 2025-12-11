import openai
import re
import json
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
from pathlib import Path

INPUT_FILE = ""
OUTPUT_FILE = ""
ERROR_FILE = ""

MODEL_NAME = "" 
API_BASE_URL = "" 
API_KEY = ""

NUM_EVALUATIONS = 2
MAX_RETRIES = 3
SAVE_INTERVAL = 5

MAX_WORKERS = 16

MAX_TOKENS = 8000
TEMPERATURE = 1.0
SYSTEM_PROMPT = """Please act as an impartial judge and evaluate the quality of the response provided by the AI assistant to the user question displayed below. Your task is to provide a single integer score from 0 to 100, where a higher score indicates a better response.
Your evaluation should consider factors such as the helpfulness, relevance, accuracy, depth, creativity, and level of detail of the response.
Be as objective as possible. Do not allow the length of the response to influence your evaluation.
After providing your explanation for your score, output your final score by strictly following this format: [[score]], where 'score' is an integer between 0 and 100. For example, [[90]]."""

USER_PROMPT_TEMPLATE = """[User Question]
{question}

[The Assistant's Answer]
{answer}

After providing your explanation for your score, output the integer score in the format [[score]]. The 'score' is an integer between 0 and 100."""

client = openai.OpenAI(api_key=API_KEY, base_url=API_BASE_URL)
lock = threading.Lock()
error_log = []


def clean_think_tags(text):
    return re.sub(r"<think>.*?</think>\s*\n", "", text, flags=re.DOTALL).strip()

def extract_score(response_text):
    pattern = r'\[\[(\d+)\]\]'
    matches = re.findall(pattern, response_text)
    if matches:
        score = int(matches[-1])
        if 0 <= score <= 100:
            return score
    return None


def call_model_with_retry(messages, max_retries=MAX_RETRIES):
    for attempt in range(max_retries):
        try:
            chat_completion = client.chat.completions.create(
                model=MODEL_NAME,
                messages=messages,
                max_tokens=MAX_TOKENS,
                temperature=TEMPERATURE
            )
            response = clean_think_tags(chat_completion.choices[0].message.content)
            return response
        except Exception as e:
            if attempt == max_retries - 1:
                raise e
    return None


def evaluate_single_response(sample_id, response_id, question, answer, eval_idx):
    user_prompt = USER_PROMPT_TEMPLATE.format(question=question, answer=answer)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt}
    ]

    try:
        response_text = call_model_with_retry(messages)
        score = extract_score(response_text)

        if score is None:
            error_msg = f"Sample {sample_id}, Response {response_id}, Eval {eval_idx+1}: Failed to extract valid score"
            with lock:
                error_log.append(error_msg)
            print(f"Evaluation {eval_idx+1}/{NUM_EVALUATIONS} - Failed to extract a valid score, recorded as -1")
            return -1

        print(f"  Evaluation {eval_idx+1}/{NUM_EVALUATIONS} - Score: {score}")
        return score

    except Exception as e:
        error_msg = f"Sample {sample_id}, Response {response_id}, Eval {eval_idx+1}: {str(e)}"
        with lock:
            error_log.append(error_msg)
        print(f"  Evaluation {eval_idx+1}/{NUM_EVALUATIONS} - Error: {str(e)}, recorded as -1")
        return -1


def evaluate_response(sample_id, response_id, question, answer):
    print(f"\nEvaluating Sample {sample_id}, Response {response_id}")
    scores = []

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {
            executor.submit(evaluate_single_response, sample_id, response_id, question, answer, i): i
            for i in range(NUM_EVALUATIONS)
        }

        for future in as_completed(futures):
            score = future.result()
            scores.append(score)

    return {
        "response_id": response_id,
        "scores": scores
    }


def save_results(data, output_file):
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"\nResults saved to: {output_file}")


def save_errors(error_file):
    if error_log:
        error_path = Path(error_file)
        error_path.parent.mkdir(parents=True, exist_ok=True)

        with open(error_file, 'w', encoding='utf-8') as f:
            for error in error_log:
                f.write(error + '\n')
        print(f"Error log saved to: {error_file}")


def load_checkpoint(output_file):
    if Path(output_file).exists():
        with open(output_file, 'r', encoding='utf-8') as f:
            return json.load(f)
    return []


def main():
    print("=" * 60)
    print("Model Evaluation Script Starting")
    print("=" * 60)
    print(f"Input file: {INPUT_FILE}")
    print(f"Output file: {OUTPUT_FILE}")
    print(f"Parallel threads: {MAX_WORKERS}")
    print(f"Evaluations per response: {NUM_EVALUATIONS}")
    print("=" * 60)

    print("\nLoading data...")
    with open(INPUT_FILE, 'r', encoding='utf-8') as f:
        input_data = json.load(f)
    print(f"Successfully loaded {len(input_data)} data samples")

    output_data = load_checkpoint(OUTPUT_FILE)
    processed_ids = {item['id'] for item in output_data}
    print(f"Resumed from checkpoint, {len(processed_ids)} samples already processed")

    samples_to_process = [s for s in input_data if s['id'] not in processed_ids]
    print(f"\nStarting to process {len(samples_to_process)} remaining samples...\n")

    for idx, sample in enumerate(tqdm(samples_to_process, desc="Overall Progress")):
        sample_id = sample['id']
        prompt = sample['prompt']
        responses = sample['responses']

        print(f"\n{'='*60}")
        print(f"Processing sample {sample_id} ({idx+1}/{len(samples_to_process)})")
        print(f"{'='*60}")

        results = []
        for response in responses:
            response_id = response['response_id']
            response_content = response['response_content']

            result = evaluate_response(sample_id, response_id, prompt, response_content)
            results.append(result)

        output_sample = sample.copy()
        output_sample['results'] = results

        output_data.append(output_sample)

        if (idx + 1) % SAVE_INTERVAL == 0:
            save_results(output_data, OUTPUT_FILE)

    print("\n" + "=" * 60)
    print("Processing complete!")
    print("=" * 60)
    save_results(output_data, OUTPUT_FILE)
    save_errors(ERROR_FILE)

    total_responses_evaluated = sum(len(s.get('responses', [])) for s in output_data)
    total_evaluations = total_responses_evaluated * NUM_EVALUATIONS
    total_errors = len(error_log)
    print(f"\nStatistics:")
    print(f"  - Total samples: {len(output_data)}")
    print(f"  - Total evaluations: {total_evaluations}")
    print(f"  - Number of errors: {total_errors}")
    if total_evaluations > 0:
        print(f"  - Success rate: {(1 - total_errors/total_evaluations)*100:.2f}%")

if __name__ == "__main__":
    main()