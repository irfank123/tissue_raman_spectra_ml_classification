import pandas as pd
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import numpy as np
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report, accuracy_score
from sklearn.svm import SVC
from sklearn.metrics import confusion_matrix
from sklearn.metrics import recall_score
import joblib
from joblib import dump
import time

""" This python script loads the best Random Forest model and eva"luates it on the new data """

#store the time at which the script started running
start_time = time.time() 
# main_data_path = "/Users/irfank/Downloads/Data for ML_most recent"
#main_data_path = "/Users/irfank/Downloads/Data for ML_most recent"
main_data_path = "/scratch/mk8328/bioengg/Data for ML_most recent"

class_folders = os.listdir(main_data_path)
class_folders_dict = {folder: os.listdir(os.path.join(main_data_path, folder))
                      for folder in class_folders if not folder.startswith('.')}

# Initialize an empty list to store DataFrames
data_frames = []

# The process below basically aggregates all the data we have in the master folder
#the function below loads each file onto the master dataframe
def load_file(file_path, label, sample_number):
    i = file_path.split('/')
    yes = i[-1]
    spectral_no = 0
    o = yes.split('_')
    if len(o) == 4:
        spectral_no = o[2]
    else:
        spectral_no = o[3]

    df = pd.read_csv(file_path, delimiter=',', skiprows=22)
    df['label'] = label
    df['sample_number'] = sample_number + " - " + spectral_no
    return df


# Function to aggregate files from a given sample folder
def aggregate_sample_folder(sample_folder_path, label, sample_number, data_frames):
    for file_name in os.listdir(sample_folder_path):
        if file_name.endswith('.csv'):
            file_path = os.path.join(sample_folder_path, file_name)
            df = load_file(file_path, label, sample_number)
            if df is not None:
                data_frames.append(df)


# Loop through each class folder and then each sample folder
for class_name in class_folders_dict:
    if class_name.startswith('.'):  # Skip system files and folders
        continue
    for sample_folder_name in class_folders_dict[class_name]:
        if not os.path.isdir(os.path.join(main_data_path, class_name, sample_folder_name)):
            continue
        sample_folder_path = os.path.join(main_data_path, class_name, sample_folder_name)
        aggregate_sample_folder(sample_folder_path, class_name, sample_folder_name, data_frames)

# Concatenate all DataFrames in the list into one DataFrame
all_data = pd.concat(data_frames, ignore_index=True)
data = all_data
#creating a column with the label and samplenumber
data['label_sample'] = data['label'] + ' ' + data['sample_number']
#dropping unnecessary columns
all_data.drop('sample_number', axis=1, inplace=True)
all_data.drop('baseline', axis=1, inplace=True)
#pivoting the data such that we get sufficient features to create a ML model (FEature Engineering)
reshaped_data = data.set_index(['label_sample', 'label', 'xaxis'])['raman'].unstack()
reshaped_data.reset_index(inplace=True)
# dropping columns which are not essential for training the model
reshaped_data.drop('label_sample', axis=1, inplace=True)

# Load the data onto a temporary variable
df = reshaped_data

dataa = df

# printing out the data to check if everything is okay
print(dataa)

""" Now we will do some necessary data prep """

# Extract features and labels
X = dataa.drop(['label'], axis=1).values
y = dataa['label'].values
print(X)
print(y)

#loading the previously trained Random Forest Model
path ='/scratch/mk8328/commented/RF/RF_model.joblib'
clf = joblib.load(path)

predictions = clf.predict(X)

# Generate a classification report to see performance metrics
report = classification_report(y, predictions)
print("Classification Report for:\n", report)

#Generates Confusion Matrix
conf_matrix = confusion_matrix(y, predictions)
print("Confusion Matrix:\n", conf_matrix)

#Prints out the Accuracy score
accuracy = accuracy_score(y, predictions)
print("Accuracy:", accuracy)

cm = conf_matrix
# Calculate sensitivity for each class
sensitivities = []
for i in range(cm.shape[0]):
    TP = cm[i, i]
    FN = np.sum(cm[i, :]) - TP
    sensitivity = TP / (TP + FN) if (TP + FN) > 0 else 0
    sensitivities.append(sensitivity)

# Calculate macro-average sensitivity
macro_sensitivity = np.mean(sensitivities)
print(f"Sensitivity: {sensitivity}")


class_count = cm.shape[0]  # Number of classes
specificities = []

for i in range(class_count):
    # True Negatives are all the cells not in the row and not in the column of class i
    tn = cm[~(i==np.arange(class_count))][:, ~(i==np.arange(class_count))].sum()
    # False Positives are all the cells in the column i except the cell at row i
    fp = cm[~(i==np.arange(class_count)), i].sum()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    specificities.append(specificity)

# Calculating macro average specificity
macro_specificity = sum(specificities) / len(specificities)
print("Specificity:", macro_specificity)

#Calculates the time taken to run the entire script
end_time = time.time()  
print(f"Runtime of the code is {end_time - start_time} seconds")
