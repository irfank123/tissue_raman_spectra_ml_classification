import matplotlib.pyplot as plt
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Flatten, Dense, Dropout
from tensorflow.keras.callbacks import ModelCheckpoint
from sklearn.metrics import confusion_matrix, classification_report
import numpy as np
import pandas as pd
import os
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv1D, MaxPooling1D, Flatten, Dropout
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import ModelCheckpoint
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.preprocessing import StandardScaler, OneHotEncoder
import plotly.graph_objects as go
from sklearn.model_selection import KFold
from tensorflow.keras.models import clone_model
from tensorflow.keras.models import load_model
import tensorflow as tf
import time
import seaborn as sns
import joblib

#store the time at which the script started running
start_time = time.time() 

""" Data Retrival and Preprocessing Phase """
#main_data_path = "/Users/irfank/Downloads/Data for ML_most recent"
#main_data_path = "/Users/irfank/Downloads/Data for ML_most recent"

#change the path to where the new data is
main_data_path = "/scratch/mk8328/bioengg/Data for ML_most recent"
class_folders = os.listdir(main_data_path)
class_folders_dict = {folder: os.listdir(os.path.join(main_data_path, folder))
                      for folder in class_folders if not folder.startswith('.')}

# Initialize an empty list to store DataFrames
data_frames = []

#The process below basically aggregates all the data we have in the master folder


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

path = "/scratch/mk8328/Finale_DL/"
key_val = "2"
saved_model_path = f'{path}deep_model_with_{key_val}_layers.h5'
save_scaler_path =  f'{path}cnn_model_scaler_function.save'
save_encoder_path =  f'{path}cnn_model_encoder_function.save'


""" Definng relevant functions that will be in use """

# Function to preprocess data
def preprocess_data(data, encoder, scaler):
    # Extract features and label and Reshape for OneHotEncoder
    labels = data['label'].values.reshape(-1, 1)  
    features = data.drop('label', axis=1)

    # One-hot encode labels
    labels_encoded = encoder.transform(labels)

    # Scale features
    features_scaled = scaler.transform(features)

    # Reshape for Conv1D, adding a channel dimension
    features_reshaped = np.expand_dims(features_scaled, axis=2)

    return features_reshaped, labels_encoded

# function to calculate the sensitivity and specificity
def compute_metrics(conf_mat):
    # Binary classification
    TN = conf_mat[0][0]
    FP = conf_mat[0][1]
    FN = conf_mat[1][0]
    TP = conf_mat[1][1]
    
    sensitivity = TP / (TP + FN) if (TP + FN) != 0 else 0
    specificity = TN / (TN + FP) if (TN + FP) != 0 else 0
    
    return sensitivity, specificity


"""Running the best deep learning model on the entire dataset"""
#Retrieving the bestmodel and the necessary encoder and scaler function that was used to train the best model
model_f = load_model(saved_model_path)
encoder = joblib.load(save_encoder_path)
scaler = joblib.load(save_scaler_path)

#this is variable where the new data will have to be fed (that is the new collected raman data (the data the doctor wants to check))
#just replace dataa with the new dataframe

#Preprocessing the data
data_reshaped, labels_encoded = preprocess_data(dataa, encoder, scaler)

# Performing the Predictions
predictions = model_f.predict(data_reshaped)
predicted_classes = np.argmax(predictions, axis=1)
true_classes = np.argmax(labels_encoded, axis=1)

# Evaluating the model by generating classification reports and Confusion Matrices
conf_mat = confusion_matrix(true_classes, predicted_classes)
print("Confusion Matrix:\n", conf_mat)
report = classification_report(true_classes, predicted_classes)
print("Classification Report:\n", report)
cm = conf_mat

#Printing out accuracy, specificty and sensitivity on the model on the entire dataset
accuracy = np.mean(predicted_classes == true_classes)
print("Accuracy on the entire dataset:", accuracy)

class_count = cm.shape[0] 
# Calculate sensitivity for each class
sensitivities = []
for i in range(class_count):
    TP = cm[i, i]
    FN = np.sum(cm[i, :]) - TP
    sensitivity = TP / (TP + FN) if (TP + FN) > 0 else 0
    sensitivities.append(sensitivity)

# Calculate the average sensitivity over all classes
macro_sensitivity = np.mean(sensitivities)

# Calculate specificity for each class
specificities = []
for i in range(class_count):
    # True Negatives are all the cells not in the row and not in the column of class i
    tn = cm[~(i==np.arange(class_count))][:, ~(i==np.arange(class_count))].sum()
    # False Positives are all the cells in the column i except the cell at row i
    fp = cm[~(i==np.arange(class_count)), i].sum()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    specificities.append(specificity)

# Calculating average specificity over all classes
macro_specificity = sum(specificities) / len(specificities)

print("Specificity of the entire dataset on the best model",macro_specificity)
print("Sensitivity of the entire dataset on the best model",macro_sensitivity)

print("")

#Calculates the time taken to run the entire script
end_time = time.time()  
print(f"Runtime of the code is {end_time - start_time} seconds")