import json
import os
import ast

def analyze_and_calculate_averages(json_path, output_path):
    categories = ["Factuality", "Precise IF", "Math", "Safety", "Focus"]

    stats = {cat: {"ipi_sum": 0, "tov_sum": 0, "count": 0} for cat in categories}
    
    stats["Overall"] = {"ipi_sum": 0, "tov_sum": 0, "count": 0}

    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"Error: File not found {json_path}")
        return
    except json.JSONDecodeError:
        print(f"Error: Could not parse JSON in file {json_path}.")
        return

    for sample in data:
        ipi = sample.get("IPI", -1.0)
        tov = sample.get("TOV", -1)
        subset_raw = sample.get("subset")

        if ipi < 0 or tov < 0:
            continue

        subset_clean = None
        if isinstance(subset_raw, str):
            try:
                decoded_bytes = ast.literal_eval(subset_raw)
                if isinstance(decoded_bytes, bytes):
                    subset_clean = decoded_bytes.decode('utf-8')
                else:
                    subset_clean = str(decoded_bytes)
            except (ValueError, SyntaxError):
                subset_clean = subset_raw

        if subset_clean in categories:
            stats[subset_clean]["ipi_sum"] += ipi
            stats[subset_clean]["tov_sum"] += tov
            stats[subset_clean]["count"] += 1

            stats["Overall"]["ipi_sum"] += ipi
            stats["Overall"]["tov_sum"] += tov
            stats["Overall"]["count"] += 1

    output_lines = []
    
    for category in categories:
        category_stats = stats[category]
        count = category_stats["count"]
        
        if count > 0:
            avg_ipi = category_stats["ipi_sum"] / count
            avg_tov = category_stats["tov_sum"] / count
        else:
            avg_ipi = 0
            avg_tov = 0
        
        output_lines.append(f"Subset: {category}")
        output_lines.append(f"  - Average IPI: {avg_ipi:.4f}")
        output_lines.append(f"  - Average TOV: {avg_tov:.4f}")
        output_lines.append(f"  - Valid Samples: {count}\n")

    overall_stats = stats["Overall"]
    overall_count = overall_stats["count"]
    if overall_count > 0:
        overall_avg_ipi = overall_stats["ipi_sum"] / overall_count
        overall_avg_tov = overall_stats["tov_sum"] / overall_count
    else:
        overall_avg_ipi = 0
        overall_avg_tov = 0

    output_lines.append("=" * 30)
    output_lines.append("Overall Average")
    output_lines.append(f"  - Average IPI: {overall_avg_ipi:.4f}")
    output_lines.append(f"  - Average TOV: {overall_avg_tov:.4f}")
    output_lines.append(f"  - Total Valid Samples: {overall_count}\n")

    output_dir = os.path.dirname(output_path)
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Created directory: {output_dir}")

    try:
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write("\n".join(output_lines))
        print(f"Analysis complete, results saved to: {output_path}")
    except IOError as e:
        print(f"Error: Failed to write to file {output_path}: {e}")


if __name__ == '__main__':
    input_json_file = ''
    output_txt_file = ''

    analyze_and_calculate_averages(input_json_file, output_txt_file)