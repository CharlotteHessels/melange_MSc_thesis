from pathlib import Path
import re
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

def get_distance(file_path):
    """Distance number from the end of the filename (e.g. '..._05' or '..._05_clipped' -> 5)."""
    stem = Path(file_path).stem
    match = re.search(r'_(\d+)(?:_clipped)?$', stem)
    return int(match.group(1)) if match else None


def lookup_phi(stem, packing_fraction_dict):
    """Find packing fraction for a file stem, with/without the '_clipped' suffix."""
    def extract(entry):
        # handles both {'packing_fraction': x, ...} and [x, ...] formats
        if isinstance(entry, dict):
            return entry['packing_fraction']
        return entry[0]

    if stem in packing_fraction_dict:
        return extract(packing_fraction_dict[stem])

    stem_clean = stem.replace("_clipped", "")
    for key, entry in packing_fraction_dict.items():
        if key.replace("_clipped", "") == stem_clean:
            return extract(entry)
    return np.nan


def points_from_data(data, distance_scale):
    """One (distance, phi) point per entry of a {distance_number: phi} dictionary."""
    return [(float(d) / distance_scale, phi) for d, phi in data.items()]


def points_per_file(files, packing_fraction_dict, distance_scale):
    """One (distance, phi) point per file, distance taken from the filename."""
    points = []
    for f in files:
        dist = get_distance(f)
        if dist is None:
            print(f"Warning: no distance found in {Path(f).name}, skipping")
            continue
        phi = lookup_phi(Path(f).stem, packing_fraction_dict)
        if np.isnan(phi):
            print(f"Warning: no packing fraction for {Path(f).name}, skipping")
            continue
        points.append((dist / distance_scale, phi))
    return points


def points_per_section(files, packing_fraction_dict, section_map, distance_scale):
    """
    One (distance, mean phi) point per section.
    section_map: {"distance": [file stems of the flights in that strip]}
    """
    files_by_stem = {Path(f).stem: f for f in files}
    points = []

    for section in sorted(section_map.keys(), key=lambda s: float(s)):
        phis = []
        for stem in section_map[section]:
            if stem not in files_by_stem:
                print(f"Warning: {stem} not found in file list, skipping")
                continue
            phi = lookup_phi(stem, packing_fraction_dict)
            if np.isnan(phi):
                print(f"Warning: no packing fraction for {stem}, skipping")
                continue
            phis.append(phi)

        if not phis:
            print(f"Warning: no valid flights in section {section}, skipping")
            continue

        points.append((float(section) / distance_scale, np.mean(phis)))

    return points


def plot_packing_fraction_glaciers(glacier_inputs, output_path, title=None,
                                   distance_scale=1.0):
    """
    glacier_inputs: {
        "Tracy": {
            "data": {distance_number: phi, ...},   # direct input, no files needed
            "distance_scale": 10,                  # optional, overrides the global one
        },
        "Illulisat": {
            "files": [list of file paths],
            "packing": packing_fraction_dict,
            "section_map": {...}                   # optional: averages flights per distance
        },
        "Helheim": {"files": [...], "packing": {...}},
        ...
    }
    distance_scale: default divisor for the distance numbers (1.0 keeps them as-is).
    """
    colors = ["#ff7f0e", "#1f77b4", "#2ca02c", "#9467bd", "#d62728",
              "#8c564b", "#e377c2", "#17becf", "#bcbd22", "#000000"]
    markers = ["o", "s", "^", "D", "v", "P", "X", "*", "<", ">", "h", "p"]

    fig, ax = plt.subplots(figsize=(12, 6))
    legend_elements = []

    for i, (glacier, info) in enumerate(glacier_inputs.items()):
        color = colors[i % len(colors)]
        marker = markers[i % len(markers)]
        scale = info.get("distance_scale", distance_scale)

        if info.get("data"):
            points = points_from_data(info["data"], scale)
        elif info.get("section_map"):
            points = points_per_section(info["files"], info["packing"],
                                        info["section_map"], scale)
        else:
            points = points_per_file(info["files"], info["packing"], scale)

        if not points:
            print(f"Warning: no valid data for {glacier}")
            continue

        points.sort(key=lambda p: p[0])   # order by distance to terminus
        x, y = zip(*points)

        ax.plot(x, y, color=color, marker=marker, linewidth=2, markersize=6)

        legend_elements.append(
            Line2D([0], [0], color=color, marker=marker, linewidth=2,
                   markersize=6, label=glacier)
        )

    # Dotted reference line at phi = 0.5
    ax.axhline(y=0.5, color="gray", linestyle=':', linewidth=1.5, alpha=0.8)

    ax.legend(handles=legend_elements, loc='best', title="Glacier")
    ax.grid(True, axis='y', alpha=0.3)
    ax.set_xlabel("Distance from terminus (km)")
    ax.set_ylabel("Packing fraction φ")
    ax.set_title(title or "Mélange packing fraction vs. distance from terminus")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved figure to: {output_path}")


if __name__ == "__main__":
    def load_json(p):
        with open(p, 'r') as f:
            return json.load(f)

    # helicopter flights -> distance strip
    ilu_section_map_helicopter = {
        "10": ["H_2026_illu_11", "H_2026_illu_12", "H_2026_illu_13"],
        "11": ["H_2026_illu_09", "H_2026_illu_10", "H_2026_illu_16"],
        "12": ["H_2026_illu_08", "H_2026_illu_17"],
        "13": ["H_2026_illu_06", "H_2026_illu_07", "H_2026_illu_18", "H_2026_illu_19"],
        "14": ["H_2026_illu_04", "H_2026_illu_05", "H_2026_illu_20", "H_2026_illu_21",
               "H_2026_illu_38", "H_2026_illu_40", "H_2026_illu_41", "H_2026_illu_42",
               "H_2026_illu_43", "H_2026_illu_44", "H_2026_illu_45"],
        "15": ["H_2026_illu_03", "H_2026_illu_22", "H_2026_illu_37"],
        "16": ["H_2026_illu_01", "H_2026_illu_02", "H_2026_illu_23", "H_2026_illu_24",
               "H_2026_illu_35", "H_2026_illu_36"],
        "17": ["H_2026_illu_25", "H_2026_illu_26", "H_2026_illu_33", "H_2026_illu_34"],
        "18": ["H_2026_illu_27", "H_2026_illu_31", "H_2026_illu_32"],
        "19": ["H_2026_illu_28", "H_2026_illu_29", "H_2026_illu_30"],
    }

    farquhar_phi = {
    0: 0.6257215516893392,
    5: 0.3027367107475259,
    10: 0.20223250900093137,
    15: 0.17004009267094877,
    20: 0.12982084294040988,
    25: 0.09169427846556959,
    30: 0.05668117187283461,
    35: 0.049292750169712254,
    40: 0.006494855354447384,
    }

    melville_phi = {
    0: 0.3772009126522881,
    5: 0.21542585014478188,
    10: 0.10887197546291037,
    15: 0.03710850856179576,
    20: 0.06431526770718118,
    25: 0.10010725127701732,
    30: 0.10816647374876907,
    35: 0.10665782215550047,
    40: 0.0017203461975028376,
    45: 0.07124728063814358,
    }

    tracy_phi = {
    0: 0.9615185720144795,
    5: 0.8164225477141589,
    10: 0.6549354353164858,
    15: 0.6606456724103783,
    20: 0.648947337149195,
    25: 0.5308622414117508,
    30: 0.4038347264588203,
    35: 0.3392821772372539,
    40: 0.29353972922918464,
    45: 0.30869870950489753,
    50: 0.2054890852184937,
    55: 0.10013370970138166,
    60: 0.16572237960339944,
    65: 0.19250388771679594,
    70: 0.286244911300627,
    75: 0.3753789154597508,
    80: 0.07335941756228022,
    85: 0.030915988945131798,
    90: 0.011817848616628199,
    95: 0.005567277878490693,
    }

    glacier_inputs = {
        "A_ilu_07052020": {
            "files": sorted(Path('./results/stats/arcticdem_07052020/').iterdir()),
            "packing": load_json('./results/iceberg_stats.json'),
            "distance_scale": 1,
        },
        "A_ilu_14032023": {
            "files": sorted(Path('./results/stats/arcticdem_14032023/').iterdir()),
            "packing": load_json('./results/iceberg_stats.json'),
            "distance_scale": 1,
        },
        "A_ilu_17072024": {
            "files": sorted(Path('./results/stats/arcticdem_17072024/').iterdir()),
            "packing": load_json('./results/iceberg_stats.json'),
            "distance_scale": 1,
        },
        "A_ilu_19072024": {
            "files": sorted(Path('./results/stats/arcticdem_19072024/').iterdir()),
            "packing": load_json('./results/iceberg_stats.json'),
            "distance_scale": 1,
        },
        "H_ilu_10062026": {
            "files": sorted(Path('./results/stats/heli_2026/').iterdir()),
            "packing": load_json('./results/iceberg_stats.json'),
            "section_map": ilu_section_map_helicopter,
            "distance_scale": 1,
        },
        "A_tracy_04052022": {"data": tracy_phi, "distance_scale": 10},
        "A_melville_04052022": {"data": melville_phi, "distance_scale": 10},
        "A_farquhar_04052022": {"data": farquhar_phi, "distance_scale": 10},
        # add more glaciers here
    }

    plot_packing_fraction_glaciers(
        glacier_inputs,
        output_path='./results/figures/packing_fraction_all_glaciers.png',
    )