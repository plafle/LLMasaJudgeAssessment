import json
import os

def calculate_and_save_accuracy(input_file_path, output_file_path):
    total = 0
    correct = 0

    try:
        with open(input_file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"Error: The input file was not found at {input_file_path}")
        return
    except json.JSONDecodeError:
        print(f"Error: Could not decode the JSON from {input_file_path}. Please check the file's format.")
        return

    for item in data:
        if item.get('result') != -1:
            total += 1
            if item.get('result') == item.get('answer'):
                correct += 1

    accuracy = (correct / total) if total > 0 else 0

    output_dir = os.path.dirname(output_file_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)

    with open(output_file_path, 'w', encoding='utf-8') as f:
        f.write(f"total: {total}\n")
        f.write(f"correct: {correct}\n")
        f.write(f"accuracy: {accuracy:.4f}\n") 

    print(f"Accuracy calculation complete. Results saved to {output_file_path}")
    print(f"Total entries (result != -1): {total}")
    print(f"Correct entries: {correct}")
    print(f"Accuracy: {accuracy:.4f}")

if __name__ == "__main__":
    input_file = ""
    output_file = ""
    calculate_and_save_accuracy(input_file, output_file)