'''
@author=Charlotte Hessels and Peter Thejll
date = June 2026
Processes raw data from tracking buoys (OMB and bird types), calculates speed
Plots speed per buoy corresponding to drone flight in the same starting location
'''
from sklearn.metrics.pairwise import haversine_distances
from math import radians
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path  


def prepare_data_OMB(file):
    df = pd.read_csv(file)
    df.columns = ['datetime', 'Latitude','Longitude']
    df.dropna(subset=['Latitude','Longitude'], inplace=True)
    df = df.reset_index(drop=True)
    df["datetime"] = pd.to_datetime(df["datetime"])
    df["time_diff_sec"] = df["datetime"].diff().dt.total_seconds()
    df['date_only'] = df['datetime'].dt.date
    return df


def prepare_data_bird(file):
    df = pd.read_csv(file)
    df.dropna(subset=['Latitude','Longitude'], inplace=True)
    df = df.reset_index(drop=True)
    df["datetime"] = pd.to_datetime(df["Timestamp_UTC"])
    df["time_diff_sec"] = df["datetime"].diff().dt.total_seconds()
    df['date_only'] = df['datetime'].dt.date
    return df

    
def haversine(start, end):
        start_rad = [radians(_) for _ in start]
        end_rad = [radians(_) for _ in end]
        result = haversine_distances([start_rad, end_rad])
        distance = result[0][1] * 6371000
        return distance

    
def calc_speeds(df, name, all_speeds):        
    speeds = []
    for itime in range (1,len(df)):
        start = df.loc[itime - 1, ['Latitude','Longitude']]
        end = df.loc[itime, ['Latitude','Longitude']]
        distance = haversine(start, end) # meters
        time_diff = df.loc[itime, 'time_diff_sec']
        if time_diff > 0:  
            speed = distance / time_diff
        speeds.append(speed) # meters per second
    
    df['speed'] = np.nan
    df.loc[1:,'speed'] = speeds
    df.head()
    daily = df.groupby('date_only')['speed'].mean()
    all_speeds = all_speeds.join(daily.to_frame(name=name),how='outer')
    return all_speeds


def plot_all_speeds_only(all_speeds, year):
    fig, axes = plt.subplots(
    nrows=len(all_speeds.columns),
    sharex=True,
    figsize=(10, 8)
    )

    ymin = np.nanmin(all_speeds.values)
    ymax = np.nanmax(all_speeds.values)
    
    for ax, col in zip(axes, all_speeds.columns):
        name = str(col).split("_", 1)[1]
        ax.plot(all_speeds.index, all_speeds[col])
        ax.set_ylabel(name, labelpad=10)
        ax.set_ylim(ymin, ymax)
        ax.grid(True)
    
  
    for ax in axes[:-1]:
        ax.tick_params(labelbottom=False)
    
    axes[-1].set_xlabel("Date")
    
    plt.xticks(rotation=45)
    fig.suptitle(f"Velocity time series and distributions ({year})", fontsize=14)
    plt.subplots_adjust(hspace=0.4)  
    plt.tight_layout()
    
    plt.savefig('./figures/trackers/' + year + '_trackers_only.png')
    plt.close()


def plot_speeds_and_violins(all_speeds, year, violin_files):
    fig, axes = plt.subplots(
        nrows=len(all_speeds.columns),
        ncols=2,
        sharex='col',
        figsize=(12, 8),
        gridspec_kw={"width_ratios": [4, 1]}
    )

    ymin = np.nanmin(all_speeds.values)
    ymax = np.nanmax(all_speeds.values)
    violin_ymin = 0
    violin_ymax = 10

    for i, col in enumerate(all_speeds.columns):
        buoy_name = str(col).split("_", 1)[1]
        ax_ts = axes[i, 0]
        ax_violin = axes[i, 1]

        ax_ts.plot(all_speeds.index, all_speeds[col])
        ax_ts.set_ylabel(buoy_name, labelpad=10)
        ax_ts.set_ylim(ymin, ymax)
        ax_ts.grid(True)

        file_list = violin_files[buoy_name]
        datasets = []

        for file in file_list:
            data_dict = np.load(file, allow_pickle=True).item()
            mean_grid = data_dict['mean']
        
            values = mean_grid.flatten()
            values = values[np.isfinite(values)]
            max_mean = np.nanmax(values)
            if max_mean > violin_ymax:
                violin_ymax = max_mean
            datasets.append(values)
            
        ax_violin.violinplot(datasets, vert=True, showmedians=True)
        ax_violin.set_ylim(violin_ymin, violin_ymax +1)
        ax_violin.set_xticks([])
        
    for i in range(len(all_speeds.columns) - 1):
        axes[i, 0].tick_params(labelbottom=False)

    axes[-1, 0].set_xlabel("Date")
    plt.setp(axes[-1, 0].get_xticklabels(), rotation=45)

    fig.suptitle(f"Daily speed of buoys (m/s) and corresponding mean mélange elevation distribution (m) ({year})")

    plt.subplots_adjust(hspace=0.4, wspace=0.1)
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    plt.savefig(f'./figures/trackers/{year}_trackers_with_violin.png')
    plt.close()

  
# To change the year, change the year attribute below, add a stats_files dictionary with files for that year and use it as input for creating the plot
if __name__=="__main__":
    year = '2022'
    window_size = 5
    input_directory = Path('./velocity_raw_data/' + year)  
    file_dir = (file for file in input_directory.iterdir() if file.is_file())
    all_speeds = pd.DataFrame()
    
    for file in file_dir:
        file_name = Path(file).stem
        if 'OMB' in file_name:
            df = prepare_data_OMB(file)
        else:
            df = prepare_data_bird(file)
            
        all_speeds = calc_speeds(df, file_name, all_speeds)

    stats_files_2022 = {
        'Havoern':['./stats/no_outliers/' + str(window_size) + 'm/30_03_2022_flight3.npy', './stats/no_outliers/' + str(window_size) + 'm/30_03_2022_flight4.npy'],
        'Mallemuk':['./stats/no_outliers/' + str(window_size) + 'm/31_03_2022_flight1.npy'],
        'Havterne':['./stats/no_outliers/' + str(window_size) + 'm/31_03_2022_flight2.npy']
    }

    stats_files_2023 = {
        'Havoern':['./stats/no_outliers/' + str(window_size) + 'm/27_03_2023_flight1.npy'],
        'Mallemuk':['./stats/no_outliers/' + str(window_size) + 'm/26_03_2023_flight1.npy'],
        'Havterne':['./stats/no_outliers/' + str(window_size) + 'm/25_03_2023_flight2.npy', './stats/no_outliers/' + str(window_size) + 'm/25_03_2023_flight1.npy'],
        'Soekonge':['./stats/no_outliers/' + str(window_size) + 'm/25_03_2023_flight2.npy', './stats/no_outliers/' + str(window_size) + 'm/25_03_2023_flight1.npy'],
        'OMB_EXB' :['./stats/no_outliers/' + str(window_size) + 'm/27_03_2023_flight3.npy'],
        'Ismaage':['./stats/no_outliers/' + str(window_size) + 'm/26_03_2023_flight2.npy']
    }

    stats_files_2024 = {
        'Ismaage':['./stats/no_outliers/' + str(window_size) + 'm/13_04_2024_flight1.npy', './stats/no_outliers/' + str(window_size) + 'm/13_04_2024_flight2.npy'],
        'OMB_GPR':['./stats/no_outliers/' + str(window_size) + 'm/13_04_2024_flight1.npy', './stats/no_outliers/' + str(window_size) + 'm/13_04_2024_flight2.npy']   
    }
    
    plot_speeds_and_violins(all_speeds, year, stats_files_2022)
    plot_all_speeds_only(all_speeds, year)
    