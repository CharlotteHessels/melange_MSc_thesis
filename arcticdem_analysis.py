'''
@author = Charlotte Hessels
date = June 2026
This file plots the elevation distributions from a glacier sorted by distance from the terminus including packing fraction and summary statistics.
Next to this, the fjord width for a given glacier can be plotted when given a list with distances.
'''
import ast
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import re

def extract_order_number(file_path):
        stem = Path(file_path).stem
        match = re.search(r'_(\d+)(?:_clipped)?$', stem)

        if match:
            return int(match.group(1))
        else:
            return 999

            
def plot_all_mean_dists(input_directory, glacier, packing_fraction_dict,window_size, decimals=2):
    files = [file for file in input_directory.iterdir() if file.is_file()]

    files = sorted(files, key=extract_order_number)

    datasets = []
    labels = []
    phi_values = []

    overall_means = []
    overall_stds = []
    overall_medians = []
    overall_mins = []
    overall_maxs = []

    for idx, file in enumerate(files):

        data = np.load(file, allow_pickle=True).item()

        mean_values = data['mean']

        # Flatten + remove NaNs
        mean_values = mean_values.flatten()
        mean_values = mean_values[~np.isnan(mean_values)]

        datasets.append(mean_values)

        # get distance from terminus from filename
        stem = Path(file).stem

        match = re.search(r'_(\d+)(?:_clipped)?$', stem)

        if match:
            dist_num = int(match.group(1))
        else:
            dist_num = idx * 5

        # Convert to km
        dist_km = dist_num / 10

        # x-axis labels
        labels.append(f"{dist_km:g}")

        #summary statistics
        overall_means.append(np.nanmean(data['mean']))
        overall_stds.append(np.nanmean(data['std']))
        overall_medians.append(np.nanmean(data['median']))
        overall_mins.append(np.nanmin(data['min']))
        overall_maxs.append(np.nanmax(data['max']))

        #get packing fraction per file
        phi = np.nan

        # Exact match
        if stem in packing_fraction_dict:
            phi = packing_fraction_dict[stem][0]

        else:
            # matching with/without "_clipped" for the 00 and 05 files
            stem_clean = stem.replace("_clipped", "")

            for key in packing_fraction_dict.keys():

                key_clean = key.replace("_clipped", "")

                if stem_clean == key_clean:
                    phi = packing_fraction_dict[key][0]
                    break

        phi_values.append(phi)

    fig, ax = plt.subplots(figsize=(12, 6))

    violin = ax.violinplot(
        datasets,
        showmedians=True
    )
    
    for body in violin['bodies']:
        body.set_facecolor("#1f77b4")
        body.set_edgecolor("black")
        body.set_alpha(0.6)

    for key in ['cbars', 'cmins', 'cmaxes']:

        if key in violin:
            violin[key].set_color("black")

    if 'cmedians' in violin:
        violin['cmedians'].set_color("black")

    # statistics textbox
    stats_text = (
        f'Mean   = {np.mean(overall_means):.2f}\n'
        f'Median = {np.mean(overall_medians):.2f}\n'
        f'Std    = {np.mean(overall_stds):.2f}\n'
        f'Min    = {np.min(overall_mins):.2f}\n'
        f'Max    = {np.max(overall_maxs):.2f}'
    )

    ax.text(
        0.98,
        0.85,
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

    #packing fraction plotting
    ax2 = ax.twinx()

    x_positions = np.arange(1, len(phi_values) + 1)

    ax2.plot(
        x_positions,
        phi_values,
        color="#ff7f0e",
        marker='o',
        linewidth=2,
        markersize=6
    )

    # Dotted reference line at phi = 0.5
    ax2.axhline(
        y=0.5,
        color="#ff7f0e",
        linestyle=':',
        linewidth=1.5,
        alpha=0.8
    )

    ax2.text(
        len(phi_values) + 1.5,
        0.5,
        "0.5",
        color="#ff7f0e",
        va='center',
        fontsize=9
    )

    ax2.set_ylabel("Packing fraction φ")
    ax2.tick_params(axis='y', colors='black')

    ax2.spines['right'].set_color('black')

    #legend 
    legend_elements = [
        Patch(
            facecolor="#1f77b4",
            edgecolor='black',
            alpha=0.6,
            label='Elevation distributions'
        ),
        Line2D(
            [0],
            [0],
            color="#ff7f0e",
            marker='o',
            linewidth=2,
            label='Packing fraction φ'
        )
    ]

    ax.legend(
        handles=legend_elements,
        loc='upper right'
    )

    ax.grid(True, axis='y', alpha=0.3)

    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels)

    ax.set_xlabel("Distance from terminus (km)")
    ax.set_ylabel("Elevation (m)")

    ax.set_title(f"{glacier} mélange elevation and packing fraction (ArcticDEM 2022)")

    ax.spines["top"].set_visible(False)
    ax2.spines["top"].set_visible(False)

    output_path = f'./figures/arcticdem/{glacier}_violin_mean_2022_{window_size}.png'

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches='tight'
    )

    plt.close()

    print(f"Saved figure to: {output_path}")


def plot_fjord_widths(widths_dict, fjord_end_dict, glacier, window_size):
    if glacier not in widths_dict:
        raise ValueError(f"{glacier} not found in widths_dict")

    if glacier not in fjord_end_dict:
        raise ValueError(f"{glacier} not found in fjord_end_dict")

    widths = np.array(widths_dict[glacier])

    # Last point inside confined fjord
    fjord_end = fjord_end_dict[glacier]

    # x positions (same as violin plots)
    x = np.arange(1, len(widths) + 1)

    # distance labels (0, 0.5, 1.0, ...)
    x_labels = np.arange(len(widths)) * 0.5

    fig, ax = plt.subplots(figsize=(12, 4))

    # -----------------------------
    # Shade open-water region
    # -----------------------------
    ax.axvspan(
        fjord_end + 1.5,
        len(widths) + 0.5,
        color="0.95",
        zorder=0
    )

    # -----------------------------
    # Plot fjord section only
    # -----------------------------
    ax.plot(
        x[:fjord_end + 1],
        widths[:fjord_end + 1],
        color="black",
        linewidth=2,
        marker="o",
        markersize=4
    )

    # -----------------------------
    # Fjord mouth indicator
    # -----------------------------
    ax.axvline(
        x=fjord_end + 1.5,
        color="gray",
        linestyle="--",
        linewidth=1.5
    )

    ax.text(
        fjord_end + 1.58,
        ax.get_ylim()[1] * 0.97,
        "Fjord mouth",
        rotation=90,
        color="gray",
        fontsize=9,
        ha="left",
        va="top"
    )

    # -----------------------------
    # Axes
    # -----------------------------
    ax.set_xticks(x)
    ax.set_xticklabels([f"{d:g}" for d in x_labels])

    ax.set_xlabel("Distance from terminus (km)")
    ax.set_ylabel("Fjord width (m)")

    ax.set_title(f"{glacier} fjord width profile")

    # -----------------------------
    # Style
    # -----------------------------
    ax.grid(True, axis="y", alpha=0.3)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()

    output_path = (
        f"./figures/arcticdem/"
        f"{glacier}_fjord_width.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Saved figure to: {output_path}")


if __name__=="__main__":
    window_size = 5 # meters
    glacier = 'Tracy'

    widths_dict = {
    "Farquhar": [
        2005,2326,2826,3157,3236,2599,3079,20000,21657
    ],

    "Melville": [
        1486,1740,1821,1967,2195,2758,3060,3472,3837,20059
    ],

    "Tracy": [
        3994,3987,4029,4046,4053,4052,4186,4275,4408,4529,4697,4868,4917,10334,18269,20242,19900,19864,19549,18504
    ]
    }
    fjord_end_dict = {
        "Farquhar": 6, 
        "Melville": 8,
         "Tracy": 12
    }

    input_path = Path('./stats/arcticdem_analysis/' + str(window_size) + 'm/' + glacier + '/')

    iceberg_stats_path = './stats/A_iceberg_stats_' + glacier + '_' + str(window_size)+'.txt'
    
    with open(iceberg_stats_path, 'r') as file:
        text = file.read()
    text = re.sub(r"np\.int64\((\d+)\)", r"\1", text)
    iceberg_stats = ast.literal_eval(text)
    
    plot_fjord_widths(widths_dict, fjord_end_dict, glacier, window_size)
    plot_all_mean_dists(input_path, glacier, iceberg_stats, window_size)

