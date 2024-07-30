import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter


# Define the directory where the text files are located
directory = "input directory location"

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

# Smoothen the means using Gaussian filter
# larger sigma means more smoothening 
smoothed_means = gaussian_filter(means, sigma=2)

# Plotting
plt.figure(figsize=(10, 6))
plt.plot(raman_shift, smoothed_means, 'r-.', linewidth=1)
plt.fill_between(raman_shift, smoothed_means - std_devs, smoothed_means + std_devs, color='r', alpha=0.2)
plt.xlabel('Raman Shift / cm^-1')
plt.ylabel('Intensity / a.u.')
#plt.grid(axis='x', linestyle='--')
plt.title('Bone Raman Spectra (Smoothed using Gaussian Filter)')

# For fat
label = ['845', '870', '892', '923', '1062', '1100', '1127', '1248', '1268', '1297', '1367', '1441', '1457', '1658',
         '1746']
xline_positions = [845, 870, 892, 923, 1062, 1100, 1127, 1248, 1268, 1297, 1367, 1441, 1457, 1658, 1746]
plt.xlim([700, 1887])

# Add vertical lines
for pos, lbl in zip(xline_positions, label):
    plt.axvline(x=pos, color='k', linestyle='-.', linewidth=0.8)
    plt.text(pos, plt.gca().get_ylim()[1] * 0.95, lbl, rotation=90, verticalalignment='top',
             horizontalalignment='center', fontsize=13)

plt.tight_layout()

df = pd.DataFrame({
    'Raman Shift':raman_shift,
    'Orginal Intensity':means,
    'Smoothened Intensity ( Gaussian Method)':smoothed_means,
    })
df.to_excel("C:/Users/Desktop/gaussian_smoothenedexcel.xlsx",index = False,engine = 'openpyxl')

directory = "input directory location"
file_name = "smooth_Guassian_try.png"

path = os.path.join(directory,file_name)
plt.savefig(path)
plt.show()