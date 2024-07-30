import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter

# Define the directory where the text files are located
directory = r'input directory location'
# Get a list of all CSV files in the directory
file_list = [f for f in os.listdir(directory) if f.endswith('.csv')]

intensity_list = []

# Loop through each CSV file
for file_name in file_list:
    file_path = os.path.join(directory, file_name)

    # Read the CSV file skipping the first 23 lines
    df = pd.read_csv(file_path, skiprows=23)

    raman_shift = df.iloc[:, 0].values
    intensity_list.append(df.iloc[:, 2].values)

# Convert intensity list to numpy array
intensity = np.array(intensity_list).T

# Calculate mean and standard deviation for each row
means = np.mean(intensity, axis=1)
std_devs = np.std(intensity, axis=1)

# Smoothing using Savitzky-Golay filter
window_size = 11  # choose an odd number, can be adjusted based on the result
polynomial_order = 3
smoothed_means = savgol_filter(means, window_size, polynomial_order)

# Plotting
plt.figure(figsize=(10, 6))
plt.plot(raman_shift, smoothed_means, 'r-.', linewidth=1)
plt.fill_between(raman_shift, smoothed_means - std_devs, smoothed_means + std_devs, color='r', alpha=0.2)
plt.xlabel('Raman Shift / cm^-1')
plt.ylabel('Intensity / a.u.')
plt.title('Bone Raman Spectra')

# For fat
label = ['845', '870', '892', '923', '1062', '1100', '1127', '1248', '1268', '1297', '1367', '1441', '1457', '1658',
         '1746']
xline_positions = [845, 870, 892, 923, 1062, 1100, 1127, 1248, 1268, 1297, 1367, 1441, 1457, 1658, 1746]
plt.xlim([700, 1887])

# Add vertical lines
for pos, lbl in zip(xline_positions, label):
    plt.axvline(x=pos, color='k', linestyle='-.', linewidth=0.8)
    plt.text(pos, plt.gca().get_ylim()[1] * 0.95, lbl, rotation=90, verticalalignment='top',
             horizontalalignment='center',fontsize =13)
    

plt.tight_layout()

directory = "input directory location"
file_name = "savitzky_golay_smoothend.png"
path = os.path.join(directory,file_name)
plt.savefig(path)
plt.show()