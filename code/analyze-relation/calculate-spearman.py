import scipy.stats as stats

metric1_values = []
metric2_values = []

output_file = ''

def calculate_and_save_spearman():
    if len(metric1_values) != len(metric2_values):
        print("Error: the length of two metrics are not equal.")
        return

    correlation_coefficient, p_value = stats.spearmanr(metric1_values, metric2_values)
    
    with open(output_file, 'w') as f:
        f.write("Spearman Correlation Coefficient Results\n")
        f.write("----------------------------------------\n")
        
        result_line = (
            f"Spearman Correlation Coefficient: {correlation_coefficient:.4f}\n"
            f"P-value: {p_value:.4f}\n"
        )
        
        print(result_line, end='')
        f.write(result_line)
            
    print(f"\nResult successfully saved in file '{output_file}' .")

if __name__ == "__main__":
    calculate_and_save_spearman()