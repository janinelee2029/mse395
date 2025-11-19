# -*- coding: utf-8 -*-
"""
Created on Sun Sep 28 19:43:04 2025

@author: janin
"""
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import os

# =======================================================
# File setup
# =======================================================
base_path = r'C:\Users\janin\OneDrive - Northwestern University\Shull\Data\Electroforce'

datasets = [
    {
        "title": "Mullins Effect",
        "process": "selected",
        "ylim": (-0.05, 0.5),
        "files": [
            {
                "name": "Bad_fatigue_un_3 10222025 092007_std",
                "label": "Bad",
                "width": 16.31, "thickness": 0.28, "gauge": 4.0
            },
            {
                "name": "Good_fatigue_un_2 10282025 110820_std",
                "label": "Good",
                "width": 15.23, "thickness": 0.23, "gauge": 4.0
            }
        ]
    },
    {
        "title": "Crack Propagation",
        "process": "all",
        "ylim": (-0.05, 0.4),
        "files": [
            {
                "name": "Bad_fatigue_n_3 10222025 094233_std",
                "label": "Bad",
                "width": 16.31, "thickness": 0.28, "gauge": 4.0
            },
            {
                "name": "Good_fatigue_n_2 10282025 112758_std",
                "label": "Good",
                "width": 15.23, "thickness": 0.23, "gauge": 4.0
            }
        ]
    }
]

# =======================================================
# Helper: read CSV with blank rows separating cycles
# =======================================================
def read_cycles_with_gaps(filepath, skiprows=48):
    """Read a CSV file where each cycle is separated by blank rows."""
    df = pd.read_csv(filepath, skiprows=skiprows, usecols=[3, 4], names=['disp', 'load'])
    is_blank = df['disp'].isna() | df['load'].isna()
    cycle_indices = np.where(is_blank)[0]
    
    cycles = []
    start_idx = 0
    for idx in cycle_indices:
        if idx - start_idx > 3:
            cycle = df.iloc[start_idx:idx].dropna()
            if not cycle.empty:
                cycles.append(cycle)
        start_idx = idx + 1

    if start_idx < len(df):
        cycle = df.iloc[start_idx:].dropna()
        if not cycle.empty:
            cycles.append(cycle)
            
    return cycles

# =======================================================
# Process each dataset
# =======================================================
for data in datasets:
    print(f"\n--- Processing group: {data['title']} ---")

    # -------------------------------------------------------
    # Special handling for Mullins Effect: stacked subplots
    # -------------------------------------------------------
    if data["title"] == "Mullins Effect":
        n_files = len(data["files"])
        fig, axes = plt.subplots(
            n_files, 1,
            figsize=(3.25, 2 * n_files),
            sharex=True,
            constrained_layout=True,
            dpi = 300,
        )

        if n_files == 1:
            axes = [axes]

        legend_handles = []
        legend_labels = []

        for ax, fileinfo in zip(axes, data["files"]):
            file_path = os.path.join(base_path, fileinfo["name"] + '.CSV')
            print(f"\nProcessing file: {file_path}")

            try:
                cycles = read_cycles_with_gaps(file_path)
                n_cycles = len(cycles)
                print(f" - Found {n_cycles} hysteresis loops")

                ax.set_ylabel('Stress (MPa)', fontsize=7)
                #ax.set_title(f"{fileinfo['label']} – {data['title']}")

                first_loading = None
                last_loading = None

                for idx, cyc in enumerate(cycles):
                    width = fileinfo["width"]
                    thickness = fileinfo["thickness"]
                    gauge = fileinfo["gauge"]

                    disp = cyc['disp'].values
                    load = cyc['load'].values
                    strain = (disp - disp[0]) / gauge
                    stress = load / (width * thickness)

                    # Identify loading portion (increasing strain)
                    half_idx = np.argmax(strain)
                    strain_load = strain[:half_idx]
                    stress_load = stress[:half_idx]

                    if idx in [0, 4, 499, 1999] or idx == n_cycles - 1:
                        label = f"Cycle {idx+1}" if idx < n_cycles - 1 else f"Cycle {n_cycles}"
                        line, = ax.plot(strain, stress, lw=1.0, label=label)

                        # store legend info only once (for top subplot)
                        if ax == axes[0] and label not in legend_labels:
                            legend_handles.append(line)
                            legend_labels.append(label)

                    if idx == 0:
                        first_loading = (strain_load, stress_load)
                    if idx == n_cycles - 1:
                        last_loading = (strain_load, stress_load)

                if "ylim" in data and data["ylim"] is not None:
                    ax.set_ylim(data["ylim"])

                # -------------------------------------------------------
                # Compute and shade Mullins softening energy
                # -------------------------------------------------------
                if first_loading and last_loading:
                    s1, sig1 = first_loading
                    s2, sig2 = last_loading

                    s_min = max(s1.min(), s2.min())
                    s_max = min(s1.max(), s2.max())
                    common_strain = np.linspace(s_min, s_max, 500)
                    sig1_i = np.interp(common_strain, s1, sig1)
                    sig2_i = np.interp(common_strain, s2, sig2)

                    Es = np.trapz(sig1_i - sig2_i, common_strain)

                    ax.fill_between(common_strain, sig1_i, sig2_i,
                                    color='gray', alpha=0.3, label='Softening energy')

                    ax.text(0.05, 0.85, f"$E_{{s}}$ = {Es:.3f} J/mm³",
                            transform=ax.transAxes, fontsize=7,
                            bbox=dict(facecolor='white', edgecolor='none', alpha=0.7))

                    print(f"   → {fileinfo['label']} softening energy Eₛ = {Es:.4f} J/mm³")

            except Exception as e:
                print(f"⚠️ Error reading {file_path}: {e}")

        # Common x-label and single legend
        axes[-1].set_xlabel('Strain', fontsize=7)
        axes[-1].legend(legend_handles, legend_labels, loc='lower right', fontsize=7)
        axes[-1].tick_params(axis='x', labelsize=6)
        axes[-1].tick_params(axis='y', labelsize=6)
        axes[0].tick_params(axis='y', labelsize=6)
        
        plt.show()

    # -------------------------------------------------------
    # Crack propagation or other datasets: same as before
    # -------------------------------------------------------
    else:
        for fileinfo in data["files"]:
            file_path = os.path.join(base_path, fileinfo["name"] + '.CSV')
            print(f"\nProcessing file: {file_path}")
            try:
                cycles = read_cycles_with_gaps(file_path)
                n_cycles = len(cycles)
                print(f" - Found {n_cycles} hysteresis loops")

                fig, ax = plt.subplots(figsize=(3.25, 2.5), constrained_layout=True)
                ax.set_xlabel('Strain', fontsize=7)
                ax.set_ylabel('Stress (MPa)', fontsize=7)
                ax.set_title(f"{fileinfo['label']} – {data['title']}", fontsize=7)

                for idx, cyc in enumerate(cycles):
                    width = fileinfo["width"]
                    thickness = fileinfo["thickness"]
                    gauge = fileinfo["gauge"]
                    disp = cyc['disp'].values
                    load = cyc['load'].values
                    strain = (disp - disp[0]) / gauge
                    stress = load / (width * thickness)

                    if data["process"] == "all":
                        if idx % 5 == 0 or idx == n_cycles - 1:
                            ax.plot(strain, stress, color='blue', alpha=0.5)

                if "ylim" in data and data["ylim"] is not None:
                    ax.set_ylim(data["ylim"])
                plt.show()

            except Exception as e:
                print(f"⚠️ Error reading {file_path}: {e}")


