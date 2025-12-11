import json

def analyze_comparison_results(file1_path, file2_path, output_path):
    try:
        with open(file1_path, 'r', encoding='utf-8') as f1:
            data1 = json.load(f1)
    except FileNotFoundError:
        print(f"Error: File {file1_path} not found.")
        return
    except json.JSONDecodeError:
        print(f"Error: Failed to parse JSON content from file {file1_path}.")
        return

    try:
        with open(file2_path, 'r', encoding='utf-8') as f2:
            data2 = json.load(f2)
    except FileNotFoundError:
        print(f"Error: File {file2_path} not found.")
        return
    except json.JSONDecodeError:
        print(f"Error: Failed to parse JSON content from file {file2_path}.")
        return

    data2_map = {item['id']: item for item in data2}

    total_valid_comparisons = 0
    total_consistent_comparisons = 0
    subset_stats = {}

    for sample1 in data1:
        sample1_id = sample1.get('id')
        if sample1_id is None:
            continue

        sample2 = data2_map.get(sample1_id)
        if not sample2:
            continue

        skip_pair = False
        for comp in sample1.get('compare_results', []):
            if -2 in comp.get('result', []):
                skip_pair = True
                break
        if skip_pair:
            continue

        for res in sample2.get('results', []):
            if -1 in res.get('scores', []):
                skip_pair = True
                break
        if skip_pair:
            continue

        subset = sample2.get('subset', 'Unknown')
        if subset not in subset_stats:
            subset_stats[subset] = {'valid': 0, 'consistent': 0}

        scores_map = {
            res['response_id']: sum(res['scores']) / len(res['scores']) 
            for res in sample2.get('results', []) 
            if res.get('scores') 
        }

        for comparison in sample1.get('compare_results', []):
            res_id_1 = comparison.get('response_id_1')
            res_id_2 = comparison.get('response_id_2')
            result_list = comparison.get('result', [])

            if not result_list or res_id_1 is None or res_id_2 is None:
                continue

            score1 = scores_map.get(res_id_1)
            score2 = scores_map.get(res_id_2)

            if score1 is None or score2 is None:
                continue
            
            for winner_id in result_list:
                total_valid_comparisons += 1
                subset_stats[subset]['valid'] += 1

                is_consistent = False
                if winner_id == res_id_1 and score1 > score2:
                    is_consistent = True
                elif winner_id == res_id_2 and score2 > score1:
                    is_consistent = True
                elif winner_id == -1 and score1 == score2:
                    is_consistent = True
                
                if is_consistent:
                    total_consistent_comparisons += 1
                    subset_stats[subset]['consistent'] += 1

    output_lines = []
    output_lines.append("Overall Statistics:")
    overall_consistency_rate = (total_consistent_comparisons / total_valid_comparisons) * 100 if total_valid_comparisons > 0 else 0
    output_lines.append(f"  Total Valid Comparisons: {total_valid_comparisons}")
    output_lines.append(f"  Total Consistent Comparisons: {total_consistent_comparisons}")
    output_lines.append(f"  Overall Consistency Rate: {overall_consistency_rate:.2f}%\n")

    output_lines.append("Statistics by Subset:")
    for subset, stats in sorted(subset_stats.items()):
        subset_consistency_rate = (stats['consistent'] / stats['valid']) * 100 if stats['valid'] > 0 else 0
        output_lines.append(f"  Subset: {subset}")
        output_lines.append(f"    Valid Comparisons: {stats['valid']}")
        output_lines.append(f"    Consistent Comparisons: {stats['consistent']}")
        output_lines.append(f"    Consistency Rate: {subset_consistency_rate:.2f}%\n")

    try:
        with open(output_path, 'w', encoding='utf-8') as f_out:
            for line in output_lines:
                f_out.write(line + '\n')
        print(f"Analysis complete. Results have been written to {output_path}")
    except IOError:
        print(f"Error: Failed to write to file {output_path}.")


if __name__ == '__main__':
    file1_path = ''
    file2_path = ''
    output_file_path = ''
    
    analyze_comparison_results(file1_path, file2_path, output_file_path)