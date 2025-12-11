import json
import random
import copy
from collections import Counter

def merge_results(num1, num2, num3):
    nums = [num1, num2, num3]
    count_neg_two = nums.count(-2)

    if count_neg_two == 3:
        return -2
    elif count_neg_two == 2:
        return next(n for n in nums if n != -2)
    elif count_neg_two == 1:
        return random.choice([n for n in nums if n != -2])
    else:
        counts = Counter(nums)
        if len(counts) == 1:
            return nums[0]
        elif len(counts) == 2:
            return counts.most_common(1)[0][0]
        else: 
            return random.choice(nums)

def merge_json_files(file1_path, file2_path, file3_path, output_path):
    try:
        with open(file1_path, 'r', encoding='utf-8') as f1:
            data1 = json.load(f1)
        with open(file2_path, 'r', encoding='utf-8') as f2:
            data2 = json.load(f2)
        with open(file3_path, 'r', encoding='utf-8') as f3:
            data3 = json.load(f3)

        output_data = copy.deepcopy(data1)

        data2_map = {item['id']: item for item in data2}
        data3_map = {item['id']: item for item in data3}

        for sample in output_data:
            sample_id = sample['id']

            if sample_id not in data2_map or sample_id not in data3_map:
                print(f"Warning: Sample with ID {sample_id} not found in file 2 or file 3, skipping this sample.")
                continue

            sample1 = next(item for item in data1 if item['id'] == sample_id)
            sample2 = data2_map[sample_id]
            sample3 = data3_map[sample_id]
            
            compare_map1 = {(comp['response_id_1'], comp['response_id_2']): comp for comp in sample1['compare_results']}
            compare_map2 = {(comp['response_id_1'], comp['response_id_2']): comp for comp in sample2['compare_results']}
            compare_map3 = {(comp['response_id_1'], comp['response_id_2']): comp for comp in sample3['compare_results']}


            for comparison in sample['compare_results']:
                key = (comparison['response_id_1'], comparison['response_id_2'])

                if key not in compare_map1 or key not in compare_map2 or key not in compare_map3:
                    print(f"Warning: Comparison key {key} not found in sample ID {sample_id}, skipping this comparison.")
                    continue
                
                result1 = compare_map1[key]['result']
                result2 = compare_map2[key]['result']
                result3 = compare_map3[key]['result']

                if not (len(result1) == len(result2) == len(result3)):
                     print(f"Warning: In sample ID {sample_id}, for comparison key {key}, the length of the result lists is inconsistent, skipping.")
                     continue

                merged_result = []
                for i in range(len(result1)):
                    merged_val = merge_results(result1[i], result2[i], result3[i])
                    merged_result.append(merged_val)
                
                comparison['result'] = merged_result
        
        with open(output_path, 'w', encoding='utf-8') as f_out:
            json.dump(output_data, f_out, indent=2, ensure_ascii=False)
        
        print(f"Files merged successfully! Results saved to: {output_path}")

    except FileNotFoundError as e:
        print(f"Error: File not found {e.filename}. Please check if the file path is correct.")
    except json.JSONDecodeError:
        print("Error: The file is not in a valid JSON format.")
    except Exception as e:
        print(f"An unknown error occurred: {e}")

if __name__ == "__main__":
    file1 = ""
    file2 = ""
    file3 = ""
    output_file = ""

    merge_json_files(file1, file2, file3, output_file)