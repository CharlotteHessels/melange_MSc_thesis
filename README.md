# Thickness vs. packing fraction: Novel UAV measurements and Earth Observation data to assess ice mélange and influences on glacier calving processes in NW Greenland
Code developed during my MSc thesis regarding ice mélange. Each file will shortly be described below. All code, ideas and algorithms are my own, except when referenced and except the plotting functions, which were created with the help of generative AI to create appropriate layout of plots.

## doming_correction.py
This file uses as input a digital surface/elevation model which may include doming, outliers and artifacts.
The doming is corrected first by fitting a polynomial to the shape of the doming present and subtracting this polynomial.
Artifacts are removed next, by removing a strip of data around the map which fall outside of an accepted range of values.
After this, lower outliers are removed and the entire map is offset to ensure the lowest value is set to 0.
Finally, the new DEM is exported as a tif file.

## stats_eval_melange.py
This file calculates summary statistics for each window in a given map.
After this is done, each window is classified as an iceberg type if relevant and the packing fraction is calculated.
Finally, this information is plotted in several ways.

## arcticdem_analysis.py
This file plots the elevation distributions from a glacier sorted by distance from the terminus including packing fraction and summary statistics.
Next to this, the fjord width for a given glacier can be plotted when given a list with distances.

## trackers_processing.py
Processes raw data from tracking buoys (OMB and bird types), calculates speed
Plots speed per buoy corresponding to drone flight in the same starting location

## method_comparison.py
This file plots the distributions including summary statistics for the same location given different methods,
namely the UAV flight and the ArcticDEM

## compare_dists_per_year.py
This file plots the distributions and packing fraction for each flight in a given year 
and gives the overall summary statistics for all flights combined for that year

