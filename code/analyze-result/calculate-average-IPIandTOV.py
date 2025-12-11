import json

def calculate_average(json_file_path, output_txt_path):
    ipi_sum = 0.0
    tov_sum = 0
    ipi_count = 0
    tov_count = 0

    try:
        with open(json_file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        for sample in data:
            if 'IPI' in sample and sample['IPI'] != -1:
                ipi_sum += float(sample['IPI'])
                ipi_count += 1
            
            if 'TOV' in sample and sample['TOV'] != -1:
                tov_sum += int(sample['TOV'])
                tov_count += 1

        average_ipi = ipi_sum / ipi_count if ipi_count > 0 else 0
        average_tov = tov_sum / tov_count if tov_count > 0 else 0

        with open(output_txt_path, 'w', encoding='utf-8') as f:
            f.write(f"Average IPI: {average_ipi}\n")
            f.write(f"Average TOV: {average_tov}\n")

        print(f"Calculation complete, results saved to: {output_txt_path}")

    except FileNotFoundError:
        print(f"Error: File not found - {json_file_path}")
    except json.JSONDecodeError:
        print(f"Error: Failed to parse JSON file - {json_file_path}")
    except Exception as e:
        print(f"An unknown error occurred: {e}")

if __name__ == '__main__':
    json_file = ''
    txt_file = ''
    calculate_average(json_file, txt_file)