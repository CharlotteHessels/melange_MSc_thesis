'''
@author = Charlotte Hessels
date = June 2026
This file plots the distributions including summary statistics for the same location given different methods,
namely the UAV flight and the ArcticDEM
'''
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import ast
import re


def plot_location_violin_pairs(
    map_pairs,
    locations_dict,
    iceberg_stats,
    output_path,
    figsize=(16, 7),
    left_color="#1f77b4",
    right_color="#ff7f0e",
    ylabel="Elevation (m)",
    title="Comparison of elevation distributions using the drone DEM and ArcticDEM",
    dpi=300,
    decimals=2):
    # ==========================================================
    # FIGURE
    # ==========================================================

    fig, ax = plt.subplots(figsize=figsize)

    all_data = []
    positions = []
    colors = []

    xtick_positions = []
    xtick_labels = []

    annotation_info = []

    spacing_between_locations = 3

    for i, (flight_name, file_left, file_right) in enumerate(map_pairs):

        data_left = np.load(file_left, allow_pickle=True)
        data_right = np.load(file_right, allow_pickle=True)

        if isinstance(data_left, np.ndarray) and data_left.dtype == object:
            data_left = data_left.item()

        if isinstance(data_right, np.ndarray) and data_right.dtype == object:
            data_right = data_right.item()

        #mean values    
        if isinstance(data_left, dict):
            vals_left = np.asarray(data_left["mean"]).flatten()
        else:
            vals_left = np.asarray(data_left).flatten()

        if isinstance(data_right, dict):
            vals_right = np.asarray(data_right["mean"]).flatten()
        else:
            vals_right = np.asarray(data_right).flatten()

        vals_left = vals_left[np.isfinite(vals_left)]
        vals_right = vals_right[np.isfinite(vals_right)]

        base_pos = i * spacing_between_locations

        left_pos = base_pos
        right_pos = base_pos + 1

        positions.extend([left_pos, right_pos])

        all_data.extend([vals_left, vals_right])

        colors.extend([left_color, right_color])

        xtick_positions.append(base_pos + 0.5)
        location = next((key for key, values in locations_dict.items() if flight_name in values), None)
        xtick_labels.append(flight_name +  '\n' + location)

        # statistics
        mean_left = np.nanmean(vals_left)
        mean_right = np.nanmean(vals_right)

        max_left = np.nanmax(vals_left)
        max_right = np.nanmax(vals_right)

        std_left = np.nanstd(vals_left)
        std_right = np.nanstd(vals_right)

        
        phi_left = iceberg_stats[Path(file_left).stem][0]
        phi_right = iceberg_stats[Path(file_right).stem][0]

        mean_diff = mean_right - mean_left
        max_diff = max_right - max_left
        std_diff = std_right - std_left
        phi_diff = phi_right - phi_left

        ymax = max(np.nanmax(vals_left), np.nanmax(vals_right))
        ymin = min(np.nanmin(vals_left), np.nanmin(vals_right))

        yrange = ymax - ymin

        text_y = ymax + (0.08 * yrange)

        annotation_info.append({
            "x": base_pos + 0.5,
            "y": text_y,
            'phi_diff': phi_diff,
            "mean_diff": mean_diff,
            "max_diff": max_diff,
            "std_diff": std_diff
        })

    violin = ax.violinplot(
        all_data,
        positions=positions,
        widths=0.8,
        showmedians=True
    )

    for body, color in zip(violin['bodies'], colors):

        body.set_facecolor(color)
        body.set_edgecolor("black")
        body.set_alpha(0.6)

    for key in ['cbars', 'cmins', 'cmaxes']:

        if key in violin:
            violin[key].set_color("black")

    if 'cmedians' in violin:
        violin['cmedians'].set_color("black")

    xmin, xmax = ax.get_xlim()

    for info in annotation_info:
        x_frac = (info["x"] - xmin) / (xmax - xmin)

        text = (
            f"Δφ = {info['phi_diff']:.{decimals}f}\n"
            f"Δmax = {info['max_diff']:.{decimals}f}\n"
            f"Δμ = {info['mean_diff']:.{decimals}f}\n"
            f"Δσ = {info['std_diff']:.{decimals}f}"
        )

        ax.text(
            x_frac,
            -0.1,   # below x-axis
            text,
            transform=ax.transAxes,
            ha='center',
            va='top',
            fontsize=9,
            bbox=dict(
                boxstyle="round,pad=0.3",
                facecolor="white",
                edgecolor="black",
                alpha=0.9
            )
        )
   
    ax.set_xticks(xtick_positions)
    ax.set_xticklabels(xtick_labels)

    ax.set_ylabel(ylabel)
    ax.set_title(title)

    ax.grid(True, axis='y', alpha=0.3)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    legend_elements = [
        Patch(
            facecolor=left_color,
            edgecolor='black',
            alpha=0.6,
            label='Drone DEM'
        ),
        Patch(
            facecolor=right_color,
            edgecolor='black',
            alpha=0.6,
            label='ArcticDEM'
        )
    ]

    ax.legend(handles=legend_elements)

    plt.tight_layout()

    output_path = Path(output_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.savefig(
        output_path,
        dpi=dpi,
        bbox_inches='tight'
    )

    plt.close()

    print(f"Saved violin plot to: {output_path}")

    
if __name__=="__main__":
    window_size = 5 # meters

    input_path = './stats/no_outliers/' + str(window_size) + 'm/'
    iceberg_stats_path = './stats/iceberg_stats_'+str(window_size)+'.txt'
    
    with open(iceberg_stats_path, 'r') as file:
        text = file.read()
    text = re.sub(r"np\.int64\((\d+)\)", r"\1", text)
    iceberg_stats = ast.literal_eval(text)

    map_pairs = [
    ("31_03_2022_flight1", input_path + '31_03_2022_flight1.npy', input_path +'A31_03_2022_flight1.npy'),
    ("30_03_2022_flight4", input_path +'30_03_2022_flight4.npy',input_path +'A30_03_2022_flight4.npy'),
    ("30_03_2022_flight3", input_path +'30_03_2022_flight3.npy', input_path +'A30_03_2022_flight3.npy' ),
    ("31_03_2022_flight2", input_path +'31_03_2022_flight2.npy',input_path +'A31_03_2022_flight2.npy'),
    ("31_03_2022_flight3", input_path +'31_03_2022_flight3.npy', input_path +'A31_03_2022_flight3.npy'),
    ("26_03_2023_flight2", input_path +'26_03_2023_flight2.npy', input_path +'A26_03_2023_flight2.npy')
    ]

    locations_dict = {
        'Melville':['25_03_2023_flight2','25_03_2023_flight1', '31_03_2022_flight3', 'A31_03_2022_flight3'],
        'Farquhar':['26_03_2023_flight1','31_03_2022_flight1', 'A31_03_2022_flight1'],
        'North Tracy':['26_03_2023_flight2','A26_03_2023_flight2'],
        'South Tracy':['13_04_2024_flight1','13_04_2024_flight2'],
        'North-west Tracy':['30_03_2022_flight3','30_03_2022_flight4','A30_03_2022_flight3','A30_03_2022_flight4' ],
        'South-west Tracy':['27_03_2023_flight1'],
        'Camp':['28_03_2023_flight1','27_03_2023_flight4', '27_03_2023_flight3', '27_03_2023_flight2', '31_03_2022_flight2','A31_03_2022_flight2'],
    }

    plot_location_violin_pairs(
        map_pairs,
        locations_dict,
        iceberg_stats,
        output_path='./figures/method_comparison/violin_comparison' + str(window_size)+ '.png'
    )
