from sklearn.svm import SVC
import pandas as pd
import os
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

"""The python file that performs the grid search for the SVM model"""
# The code below reads through all the data and creates the master dataframe that contains all the data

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

# Same setup for data splitting
path_for_saving = "/scratch/mk8328/bioengg/SVM_testing/"
data_x = df.drop(['label'], axis=1)
data_y = df['label']
kfold = StratifiedKFold(n_splits=10, random_state=123, shuffle=True)
ranges = range(1, 11)

for i, (train_idx, test_idx) in zip(ranges, kfold.split(data_x, data_y)):
    print(i)
    X_train, X_test = data_x.iloc[train_idx, :], data_x.iloc[test_idx, :]
    y_train, y_test = data_y.iloc[train_idx], data_y.iloc[test_idx]
    train_concat = pd.concat([y_train, X_train], axis=1)
    test_concat = pd.concat([y_test, X_test], axis=1)
    train_concat.to_csv(f"{path_for_saving}train_{i:02d}.csv", index=False)
    test_concat.to_csv(f"{path_for_saving}test_{i:02d}.csv", index=False)

# Setting up the SVM classifier
svm_pipeline = make_pipeline(StandardScaler(), SVC(random_state=123))

# Grid search parameters
param_grid = {
    'svc__C': [0.001,0.0001,0.01, 0.1, 1, 10, 100],
    'svc__gamma': [1, 0.1, 0.01, 0.001, 0.0001,'scale', 'auto',100],
    'svc__kernel': ['linear','rbf', 'poly',],
    'svc__degree': [2, 3, 4, 5]
}

# Grid search setup
gs_svm = GridSearchCV(svm_pipeline, param_grid, cv=5, verbose=True, n_jobs=-1)

# Perform a grid search for each data set
for i in ranges:
    print(i)
    train = pd.read_csv(f"{path_for_saving}train_{i:02d}.csv")
    train_x = train.drop(['label'], axis=1)
    train_y = train['label']
    gs_svm.fit(train_x, train_y)
    print(gs_svm.best_estimator_)

#The follwoing parameter is chosen to be the best after the Gridsearch
"""
Pipeline(steps=[('standardscaler', StandardScaler()),
                ('svc',
                 SVC(C=0.01, degree=2, gamma=1, kernel='linear',
                     random_state=123))])
"""
