import os
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gaussian_kde
from matplotlib.ticker import MultipleLocator, FormatStrFormatter

plt.rcParams['font.size'] = 18
plt.rcParams['font.family'] = 'serif' 

file_path_hard = ''
file_path_easy = ''


def load_cov_data_from_txt(file_path):
    cov_values = []
    
    if not os.path.isfile(file_path):
        print(f'Error: File {file_path} not found.')
        return cov_values

    print(f'Processing file: {file_path}')
    with open(file_path, 'r', encoding='utf-8') as file:
        for line in file:
            if not line.strip():
                continue
            
            try:
                parts = line.split(',')
                if len(parts) > 1 and 'CoV:' in parts[1]:
                    cov_str = parts[1].split(':')[1].strip()
                    cov_values.append(float(cov_str))
            except (IndexError, ValueError) as e:
                print(f'Warning: Could not parse line "{line.strip()}". Error: {e}')
                
    return cov_values


def plot_density(data, label, color, alpha, linewidth):
    if not data:
        print(f"Warning: Data for label '{label}' is empty, cannot plot.")
        return

    kde = gaussian_kde(data)
    x_min = min(data) - 0.1 * (max(data) - min(data))
    x_max = max(data) + 0.1 * (max(data) - min(data))
    x_values = np.linspace(x_min, x_max, 500)
    kde_values = kde.evaluate(x_values)

    plt.fill_between(x_values, kde_values, alpha=alpha, color=color, label=label, linewidth=linewidth)


def main():
    cov_data_hard = load_cov_data_from_txt(file_path_hard)
    cov_data_easy = load_cov_data_from_txt(file_path_easy)

    if not cov_data_hard and not cov_data_easy:
        print("All data is empty, exiting program.")
        return
        
    plt.figure(figsize=(10, 6))
    alpha = 0.5
    line_width = 3

    plot_density(cov_data_hard, 'Hard Task', "#91BAFF", alpha, line_width)
    plot_density(cov_data_easy, 'Easy Task', "#96f280", alpha, line_width)

    plt.title('Distribution of CoV Values', fontsize=28, pad=12)
    plt.xlabel('Coefficient of Variation (CoV)', fontsize=24)
    plt.ylabel('Density', fontsize=24)
    
    plt.xticks(fontsize=20)
    plt.yticks(fontsize=20)
    
    plt.subplots_adjust(left=0.12, right=0.98, top=0.90, bottom=0.16)
    
    plt.legend(prop={'size': 22})
    
    plt.xlim(left=0) 
    plt.ylim(bottom=0)

    output_path = 'sample.jpg'
    plt.savefig(output_path, dpi=300, format='jpg')
    print(f"Image saved to: {output_path}")


if __name__ == '__main__':
    main()