import pandas as pd
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import StratifiedKFold
"""This python performs 2 gridtirals on the data."""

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
#directory to save all the temporrary files we get from splitting up the main dataframe
# The split is done to create ML models on different subsets of the data and then a GRIDSEARCH is performed on each subset
path_for_saving = "/scratch/mk8328/bioengg/ps10-samples/"



#Data Preparation
data_x = df.drop(['label'], axis=1)
data_y = df['label']

# Splitting the dataset in 10 by shuffling all data around 
kfold = StratifiedKFold(n_splits = 10, random_state=123, shuffle=True)
ranges = range(1,11)
for i, (train_idx, test_idx) in zip(ranges,(kfold.split(data_x, data_y))):
    print(i)
    X_train = data_x.iloc[train_idx, :]
    X_test = data_x.iloc[test_idx, :]
    y_train = data_y.iloc[train_idx]
    y_test = data_y.iloc[test_idx]
    train_concat = pd.concat([y_train, X_train],axis=1)
    test_concat = pd.concat([y_test, X_test],axis=1)
    train_concat.to_csv(path_for_saving+"train_"+"%02.f"%(i)+".csv", index=False)
    test_concat.to_csv(path_for_saving+"test_"+"%02.f"%(i)+".csv", index=False)


clf_cv = RandomForestClassifier()
# First a broad GRID search is performed
search_params = {
     'n_estimators'      : [150, 200,250, 300,350,400, 500, 550],
      'max_features'      : ["sqrt", 20, 30, 40, 50, 60, 70],
      'random_state'      : [123],
}

# Grid search setting
gs = GridSearchCV(clf_cv,          # model
                  search_params,   # search parameters
                  cv=5,            # cross validation
                  verbose=True,    # display log
                  n_jobs=-1)       # Number of parallel processing CPU cores. -1: using all processors


# Perform a grid search for each data set
# The reults are displayyed for each subset
ranges = range(1,11)
for i in ranges:
    print(i)
    train = pd.read_csv(path_for_saving+"train_"+"%02.f"%(i)+".csv")
    train_x = train.drop(['label'], axis=1)
    train_y = train['label']
    gs.fit(train_x, train_y)
    print(gs.best_estimator_) # print the result. checke 'n_estimators' and 'max_features'



# Set parameters for 2nd GridSearch
# If you can't decide in the 1st step, narrow down or change the number of parameters and search again
search_params = {
     'n_estimators'      : [200,300,400,500,600],
      'max_features'      : ["sqrt",30,35,45,50,55],
      'random_state'      : [123],
}
# Grid search setting_2nd
gs = GridSearchCV(clf_cv,
                  search_params,
                  cv=5,
                  verbose=True,
                  n_jobs=-1)


# Perform a grid search for each data set_2nd
# Prints out the ideal parameters for each subset after performing the Grdisearch on it
for i in ranges:
    print(i)
    train = pd.read_csv(path_for_saving+"train_"+"%02.f"%(i)+".csv")
    train_x = train.drop(['label'], axis=1)
    train_y = train['label']
    gs.fit(train_x, train_y)
    print(gs.best_estimator_)

#RandomForestClassifier(max_features=40, n_estimators=250, random_state=123)