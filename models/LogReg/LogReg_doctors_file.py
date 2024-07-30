import itertools
import os
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import StratifiedKFold, LeaveOneOut, ShuffleSplit
from sklearn.utils import resample
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
from sklearn.preprocessing import label_binarize, StandardScaler
from sklearn.metrics import roc_curve, auc, classification_report, accuracy_score
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import confusion_matrix
from sklearn.metrics import recall_score

"""This python file is intended to be used to classify new data with best trained model which is log_reg_model.joblib which we got from LogReg_10.py"""
# The code below reads through all the data and creates the master dataframe that contains all the data

# initialising location paths
path_for_saving ="/scratch/mk8328/bioengg/Lr_test-1/"
# main_data_path = "/Users/irfank/Downloads/Data for ML_most recent"
#main_data_path = "/Users/irfank/Downloads/Data for ML_most recent"

"""change the path to where the new data is"""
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


#loading the best logreg model
path = "/scratch/mk8328/Finale_DL/"
log_reg_model =  f'{path}log_reg_model.joblib'
log_reg = joblib.load(log_reg_model)

clf_cv = log_reg

#predictions are done
predictions = clf_cv.predict(X)

# Generate a classification report to see performance metrics
report = classification_report(y, predictions)
print("Classification Report for:\n", report)

#Confusion Matrix is generated
conf_matrix = confusion_matrix(y, predictions)
print("Confusion Matrix:\n", conf_matrix)

accuracy = accuracy_score(y, predictions)
print("Accuracy:", accuracy)

cm = conf_matrix
class_count = cm.shape[0]  # Number of classes

# Calculate sensitivity for each class
sensitivities = []
for i in range(class_count):
    TP = cm[i, i]
    FN = np.sum(cm[i, :]) - TP
    sensitivity = TP / (TP + FN) if (TP + FN) > 0 else 0
    sensitivities.append(sensitivity)

# Calculate average of all classess
macro_sensitivity = np.mean(sensitivities)
print(f"Sensitivity: {macro_sensitivity}")

# Calculate specificity for each class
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
