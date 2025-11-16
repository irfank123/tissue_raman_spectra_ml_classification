import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Define the directory where the text files are located
directory = r'/Users/Desktop/data_from_experiment'

# Get a list of all text files in the directory
file_list = [f for f in os.listdir(directory) if f.endswith('.txt')]

data = []
data1 = []

# Loop through each text file
for i, file_name in enumerate(file_list, start=1):
    file_path = os.path.join(directory, file_name)

    # Read the data skipping the first 14 lines
    file_data = np.loadtxt(file_path, skiprows=14)

    raman_shift = file_data[:, 0]
    intensity = file_data[:, 1]

    # Find the index of the peak you want to replace
    peak_index = np.where(raman_shift == 612.002)[0]
    peak_index2 = np.where(raman_shift == 608.132)[0]

    if len(peak_index) > 0:
        new_intensity = (intensity[peak_index[0] - 5] + intensity[peak_index[0] + 5]) / 2
        intensity[peak_index] = new_intensity
        print("1st Peak replaced successfully.")
    else:
        print("1st Peak not found.")

    if len(peak_index2) > 0:
        new_intensity2 = (intensity[peak_index2[0] - 1] + intensity[peak_index2[0] + 1]) / 2
        intensity[peak_index2] = new_intensity2
        print("2nd Peak replaced successfully.")
    else:
        print("2nd Peak not found.")

    ix1 = np.argmin(np.abs(raman_shift - 1))
    ix2 = np.argmin(np.abs(raman_shift - 2000))

    bkgnd = np.zeros(len(raman_shift))

    # Append the columns to the data list
    data.append(np.column_stack((raman_shift[ix1:ix2], bkgnd[ix1:ix2], intensity[ix1:ix2])))
    data1.append(np.column_stack((raman_shift[ix1:ix2], intensity[ix1:ix2])))

    # Save the data array to a file
    save_directory = r'/Users/Desktop/PI LAB/test'
    # insert the name of the tissue you are working on and the sample number
    base_filename = 'Muscle_sample3'
    current_filename = os.path.join(save_directory, f"{base_filename}_{i:02}.csv")
    # insert the name of the tissue you are working on
    tissue_name = "Muscle"
    df = pd.DataFrame(data[-1], columns=['Raman_shift', 'Background', f'{tissue_name}_{i}'])
    df.to_csv(current_filename, index=False)

# Plot the data
for d in data1:
    plt.plot(d[:, 0], d[:, 1], '-')
    plt.xlabel('Raman shift / cm^-1')
    plt.ylabel('Intensity / a.u.')

plt.show()
