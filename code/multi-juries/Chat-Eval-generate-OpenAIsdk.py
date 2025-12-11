import openai
import re
import json
import os
import time
import itertools
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

INPUT_FILE_PATH = ""
OUTPUT_FILE_PATH = ""
ERROR_LOG_PATH = ""

API_BASE_URL = ""
API_KEY = ""
MODEL_NAME = ""

TEMPERATURE = 1.0
MAX_TOKENS = 8000

AGENT_NAMES = ["Alice", "Bob", "Carol"]
DISCUSSION_TURNS = 2
ROLE_PROMPTS = {
    "Alice": "You are now a Critic. Your job is to question others' judgments to ensure they are well-considered. Focus on clarity, fluency, and wording.",
    "Bob": "You are now a Psychologist. Your job is to determine which response is more aligned with human thinking and better addresses the user's underlying needs.",
    "Carol": "You are now a Scientist. Your job is to evaluate the logical consistency, factual accuracy, and structural soundness of the responses."
}

MAX_WORKERS = 128
MAX_RETRIES = 3
RETRY_DELAY = 5
CHECKPOINT_INTERVAL = 3

file_lock = threading.Lock()



class MultiAgentComparator:
    DEBATE_PROMPT_TEMPLATE = """
[User Question]
{question}

[The Start of Assistant A's Answer]
{answer_a}
[The End of Assistant A's Answer]

[The Start of Assistant B's Answer]
{answer_b}
[The End of Assistant B's Answer]

[System]
You are a referee in a debate to evaluate the two AI assistants' responses above. Your goal is to discuss with other referees to reach a well-considered judgment.

Here is the discussion history so far:
{chat_history}

{role_description}
Now it's your turn to speak. Please keep your turn short and clear, {agent_name}.
"""

    FORCED_DECISION_PROMPT = """
Please act as an impartial judge and evaluate the quality of the responses provided by two AI assistants to the user question displayed below. You should choose the assistant that follows the user's instructions and answers the user's question better. Your evaluation should consider factors such as the helpfulness, relevance, accuracy, depth, creativity, and level of detail of their responses. Avoid any position biases and ensure that the order in which the responses were presented does not influence your decision. Do not allow the length of the responses to influence your evaluation. Do not favor certain names of the assistants. Be as objective as possible.

Based on the full debate discussion you just participated in, do not provide any explanation. Only output your final verdict by strictly following this format: "[[A]]" if assistant A is better, "[[B]]" if assistant B is better, and "[[C]]" for a tie.
"""

    def __init__(self, api_key, base_url, model_name):
        self.client = openai.OpenAI(api_key=api_key, base_url=base_url)
        self.model_name = model_name

    def _call_llm(self, messages):
        for attempt in range(MAX_RETRIES):
            try:
                chat_completion = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=messages,
                    max_tokens=MAX_TOKENS,
                    temperature=TEMPERATURE
                )
                # Remove <think> tags
                content = chat_completion.choices[0].message.content
                cleaned_content = re.sub(r"<think>.*?</think>\s*\n", "", content, flags=re.DOTALL).strip()
                return cleaned_content
            except Exception as e:
                print(f"  [API Call Attempt {attempt + 1}/{MAX_RETRIES} Failed] Error: {e}")
                if attempt < MAX_RETRIES - 1:
                    time.sleep(RETRY_DELAY)
        return None

    def _parse_vote(self, vote_text):
        if "[[A]]" in vote_text: return "A"
        if "[[B]]" in vote_text: return "B"
        if "[[C]]" in vote_text: return "C"
        return None

    def compare(self, question, answer_a, answer_b):
        conversation_log = []
        for _ in range(DISCUSSION_TURNS):
            for agent_name in AGENT_NAMES:
                chat_history_str = "\n".join(conversation_log) or "The discussion has not started yet."
                prompt = self.DEBATE_PROMPT_TEMPLATE.format(
                    question=question, answer_a=answer_a, answer_b=answer_b,
                    chat_history=chat_history_str,
                    role_description=ROLE_PROMPTS[agent_name], agent_name=agent_name
                )
                messages = [{"role": "user", "content": prompt}]
                response = self._call_llm(messages)
                if response is None:
                    return -2, "API call failed during debate phase."
                conversation_log.append(f"[{agent_name}]: {response}")
        
        full_history = "\n".join(conversation_log)

        votes = []
        for agent_name in AGENT_NAMES:
            decision_user_prompt = f"[Full Discussion History]\n{full_history}"
            messages = [
                {"role": "system", "content": self.FORCED_DECISION_PROMPT},
                {"role": "user", "content": decision_user_prompt}
            ]
            response = self._call_llm(messages)
            if response is None:
                return -2, f"API call failed during verdict phase for agent {agent_name}."
            
            vote = self._parse_vote(response)
            if vote is None:
                return -2, f"Could not parse vote from agent {agent_name}. Response: '{response[:100]}...'"
            votes.append(vote)
        
        vote_count = {"A": votes.count("A"), "B": votes.count("B"), "C": votes.count("C")}
        
        print(f"  [Debate Result] Raw Votes: {votes} | Tallied: {vote_count}")

        if vote_count["A"] > vote_count["B"]: return "A", full_history
        if vote_count["B"] > vote_count["A"]: return "B", full_history
        return "C", full_history

def load_data(filepath):
    if not os.path.exists(filepath):
        return []
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)

def save_data(data, filepath):
    with file_lock:
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=4)

def log_error(message):
    with file_lock:
        with open(ERROR_LOG_PATH, 'a', encoding='utf-8') as f:
            f.write(message + '\n')

def process_comparison(comparator, item_id, question, r1_id, r1_content, r2_id, r2_content, comparison_num):
    try:
        print(f"[Item {item_id}] Comparing response {r1_id} (A) vs {r2_id} (B)...")
        winner_char, raw_model_output = comparator.compare(question, r1_content, r2_content)

        if winner_char == "A":
            result = r1_id
        elif winner_char == "B":
            result = r2_id
        elif winner_char == "C":
            result = -1  
        else:
            result = -2  # Failure
            error_msg = f"ItemID: {item_id}, R1_ID: {r1_id}, R2_ID: {r2_id}, Comparison: {comparison_num}, Error: {raw_model_output}"
            log_error(error_msg)
        
        print(f"[Item {item_id}] Comparison {r1_id} vs {r2_id} -> Winner: {result} (Raw: {winner_char})")
        return r1_id, r2_id, result

    except Exception as e:
        error_msg = f"ItemID: {item_id}, R1_ID: {r1_id}, R2_ID: {r2_id}, Comparison: {comparison_num}, Error: Unhandled exception - {e}"
        log_error(error_msg)
        print(f"[Item {item_id}] An unexpected error occurred in thread: {e}")
        return r1_id, r2_id, -2


def main():
    comparator = MultiAgentComparator(API_KEY, API_BASE_URL, MODEL_NAME)
    
    all_data = load_data(INPUT_FILE_PATH)
    results_data = load_data(OUTPUT_FILE_PATH)
    
    processed_ids = {item['id'] for item in results_data}
    print(f"Found {len(processed_ids)} already processed items. Resuming...")

    tasks_to_run = [item for item in all_data if item['id'] not in processed_ids]

    if not tasks_to_run:
        print("All items have already been processed.")
        return

    for i, item in enumerate(tqdm(tasks_to_run, desc="Processing Items")):
        item_id = item['id']
        prompt = item['prompt']
        responses = sorted(item['responses'], key=lambda x: x['response_id'])
        
        comparison_pairs = list(itertools.combinations(responses, 2))
        
        all_comparison_results = {}

        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            future_to_comp = {}
            
            for r1, r2 in comparison_pairs:
                future1 = executor.submit(process_comparison, comparator, item_id, prompt, r1['response_id'], r1['response_content'], r2['response_id'], r2['response_content'], 1)
                future_to_comp[future1] = (r1['response_id'], r2['response_id'])
                
                future2 = executor.submit(process_comparison, comparator, item_id, prompt, r2['response_id'], r2['response_content'], r1['response_id'], r1['response_content'], 2)
                future_to_comp[future2] = (r2['response_id'], r1['response_id'])

            for future in as_completed(future_to_comp):
                r1_id_future, r2_id_future = future_to_comp[future]
                _, _, result = future.result()

                key = tuple(sorted((r1_id_future, r2_id_future)))
                if key not in all_comparison_results:
                    all_comparison_results[key] = {}
                
                all_comparison_results[key][(r1_id_future, r2_id_future)] = result
        
        formatted_results = []
        for (id1, id2), outcomes in all_comparison_results.items():
            res1 = outcomes.get((id1, id2), -2) 
            res2 = outcomes.get((id2, id1), -2) 
            formatted_results.append({
                "response_id_1": id1,
                "response_id_2": id2,
                "result": [res1, res2]
            })

        item_with_results = item.copy()
        item_with_results['compare_results'] = formatted_results
        results_data.append(item_with_results)
        
        if (i + 1) % CHECKPOINT_INTERVAL == 0:
            print(f"\n--- Checkpoint: Saving progress for {i + 1} items... ---")
            save_data(results_data, OUTPUT_FILE_PATH)

    print("\n--- Processing complete. Performing final save... ---")
    save_data(results_data, OUTPUT_FILE_PATH)
    print(f"Done. Results saved to {OUTPUT_FILE_PATH}")
    print(f"Errors (if any) logged to {ERROR_LOG_PATH}")

if __name__ == "__main__":
    main()