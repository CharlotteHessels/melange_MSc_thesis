'''
@author = Charlotte Hessels
date = June 2026
This file plots the distributions for each flight in a given year and gives the overall summary statistics for all flights combined for that year
'''
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path 


def plot_all_mean_dists(year, window_size):
    input_directory = Path('./stats/no_outliers/' + str(window_size) + 'm/'+year)
    file_dir = (file for file in input_directory.iterdir() if file.is_file())

    datasets = []
    labels = []

    overall_means = []
    overall_stds = []
    overall_medians = []
    overall_mins = []
    overall_maxs = []
    
    for file in file_dir:
        data = np.load(file, allow_pickle=True).item()
        
        mean_values = data['mean']
        
        # Flatten + remove NaNs 
        mean_values = mean_values.flatten()
        mean_values = mean_values[~np.isnan(mean_values)]
        
        datasets.append(mean_values)
        labels.append(Path(file).stem)

        overall_means.append(np.nanmean(data['mean']))
        overall_stds.append(np.nanmean(data['std']))
        overall_medians.append(np.nanmean(data['median']))
        overall_mins.append(np.nanmin(data['min']))
        overall_maxs.append(np.nanmax(data['max']))
        
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.violinplot(datasets, showmedians=True)

    stats_text = (
        f'Mean = {np.mean(overall_means):.2f}\n'
        f'Median = {np.mean(overall_medians):.2f}\n'
        f'Std = {np.mean(overall_stds):.2f}\n'
        f'Min = {np.min(overall_mins):.2f}\n'
        f'Max = {np.max(overall_maxs):.2f}'
    )

    ax.text(
        0.98, 0.98,
        stats_text,
        transform=ax.transAxes,
        ha='right',
        va='top',
        fontsize=9,
        fontfamily='monospace',
        bbox=dict(
            boxstyle='round',
            facecolor='white',
            alpha=0.85,
            edgecolor='black'
        )
    )
    
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels, rotation=30, ha='right')
    ax.set_ylabel("Elevation (m)")
    ax.set_title("Mean elevation distributions for "+str(year))
    plt.subplots_adjust(bottom=0.3)
    plt.savefig(f'./figures/per_year_dist/{year}_violin_mean.png')
    plt.close()

if __name__=="__main__":
    window_size = 5
    year = '2024'
    plot_all_mean_dists(year, window_size)