from sklearn.metrics import confusion_matrix
from sklearn.feature_selection import RFE
from sklearn.inspection import permutation_importance
import itertools
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import label_binarize, StandardScaler
from sklearn.metrics import roc_curve, auc, classification_report, accuracy_score
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.pipeline import make_pipeline
import joblib
import time

"""This python file is the doctors file for the SVM model."""
path_for_saving = "/scratch/mk8328/bioengg/SVM_testing/"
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

def load_file(file_path, label, sample_number):
    i = file_path.split('/')
    yes = i[-1]
    spectral_no = 0
    o = yes.split('_')
    if len(o) == 4:
        spectral_no = o[2]
    else:
        spectral_no = o[3]
    #naming the spectral numbers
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
# prinitng all the data we after aggreating all files inside all the folders to check if there is any weird mistakes
print(all_data)
data = all_data

#CREATING A NEW COLUMN CALLED label_sample that is the a combination of the label and sample number(inlcudes both the sample number and the spectral number)
data['label_sample'] = data['label'] + ' ' + data['sample_number']
#dropping the sample number and baseline column
all_data.drop('sample_number', axis=1, inplace=True)
all_data.drop('baseline', axis=1, inplace=True)

#pivot table creation
reshaped_data = data.set_index(['label_sample', 'label', 'xaxis'])['raman'].unstack()
#removing the index that is formed after the creationof the pivot table
reshaped_data.reset_index(inplace=True)
#dropping the label_sample now because we dont need while creating the ML model
reshaped_data.drop('label_sample', axis=1, inplace=True)

# Loading the prepared into a variable
data = reshaped_data
#checking if everything is alright
print(data)
# Separate features and target labels
X = data.drop(['label'], axis=1)
y = data['label']



path_clf = '/scratch/mk8328/commented/SVM/SVM_model.joblib'
# load the model we trained initially
clf = joblib.load(path_clf)

# Make predictions
y_pred = clf.predict(X)

# Evaluate the model
svm_accuracy = accuracy_score(y, y_pred)
svm_classification_report = classification_report(y, y_pred)

print(f"Accuracy of SVM model: {svm_accuracy}")
print(f"Classification Report for SVM model:\n{svm_classification_report}")
svm_confusion_matrix = confusion_matrix(y, y_pred)
print("Confusion Matrix for SVM model:\n", svm_confusion_matrix)


cm = svm_confusion_matrix
# Calculate sensitivity for each class
sensitivities = []
for i in range(cm.shape[0]):
    TP = cm[i, i]
    FN = np.sum(cm[i, :]) - TP
    sensitivity = TP / (TP + FN) if (TP + FN) > 0 else 0
    sensitivities.append(sensitivity)

# Calculate macro-average sensitivity
macro_sensitivity = np.mean(sensitivities)
print(f"Sensitivity: {macro_sensitivity}")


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
