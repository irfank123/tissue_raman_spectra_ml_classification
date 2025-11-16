import pandas as pd
import os
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import label_binarize, StandardScaler
from sklearn.model_selection import StratifiedKFold, GridSearchCV, train_test_split
from sklearn.linear_model import LogisticRegression

def sample_dependent_split(X, y, sample_ids, test_size=0.2, random_state=42):
    """
    Split the data ensuring all spectra from the same sample stay together.
    
    Parameters:
    X: Features
    y: Labels
    sample_ids: Array of sample identifiers (e.g., 'Fat 1', 'Bone 2', etc.)
    test_size: Proportion of samples to include in the test set
    random_state: Random seed for reproducibility
    
    Returns:
    X_train, X_test, y_train, y_test
    """
    # Get unique sample IDs
    unique_samples = np.unique(sample_ids)
    
    # Split the samples (not individual spectra)
    train_samples, test_samples = train_test_split(
        unique_samples, test_size=test_size, random_state=random_state, 
        stratify=[s.split()[0] for s in unique_samples]
    )
    
    # Create masks for the train and test sets
    train_mask = np.array([sample in train_samples for sample in sample_ids])
    test_mask = np.array([sample in test_samples for sample in sample_ids])
    
    # Split the data according to the masks
    X_train, y_train = X.loc[train_mask], y.loc[train_mask]
    X_test, y_test = X.loc[test_mask], y.loc[test_mask]
    
    print(f"Training set: {len(X_train)} spectra from {len(train_samples)} samples")
    print(f"Test set: {len(X_test)} spectra from {len(test_samples)} samples")
    
    return X_train, X_test, y_train, y_test, train_mask, test_mask

"""The python file where the grid trial is done to find the ideal model for the Logistic Regression Model"""

# The code below reads through all the data and creates the master dataframe that contains all the data

# main_data_path = "/Users/irfank/Downloads/Data for ML_most recent"
main_data_path = "/Users/irfank/Downloads/Data for ML_most recent"
#main_data_path = "/scratch/mk8328/bioengg/Data for ML_most recent"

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

# Creating a column with the label and samplenumber
data['label_sample'] = data['label'] + ' ' + data['sample_number']

# Create sample_id from label_sample for sample-dependent splitting
# This extracts just the label and sample number without the spectral number
data['sample_id'] = data['label_sample'].apply(lambda x: x.split(' - ')[0])

# Dropping unnecessary columns
all_data.drop('sample_number', axis=1, inplace=True)
all_data.drop('baseline', axis=1, inplace=True)

# Pivoting the data such that we get sufficient features to create a ML model (Feature Engineering)
reshaped_data = data.set_index(['label_sample', 'label', 'xaxis'])['raman'].unstack()
reshaped_data.reset_index(inplace=True)

# Preserve sample_id information for the reshaped data
sample_id_map = data[['label_sample', 'sample_id']].drop_duplicates().set_index('label_sample')['sample_id']
reshaped_data['sample_id'] = reshaped_data['label_sample'].map(sample_id_map)

# Dropping columns which are not essential for training the model
reshaped_data.drop('label_sample', axis=1, inplace=True)

# Load the data onto a temporary variable
df = reshaped_data

# Directory to save all the temporary files created from splitting up the main dataframe
path_for_saving = "/Users/irfank/Github_Master/tissue_classification_with_raman_spectral/models/temp"
os.makedirs(path_for_saving, exist_ok=True)

# Preparing the data
data_x = df.drop(['label', 'sample_id'], axis=1)
data_y = df['label']
sample_ids = df['sample_id'].values

# Set up for 10-fold cross-validation
kfold = StratifiedKFold(n_splits=10, random_state=123, shuffle=True)
ranges = range(1, 11)

# Get unique sample IDs and their corresponding labels for stratified split
unique_samples = np.unique(sample_ids)
sample_labels = {sample: df[df['sample_id'] == sample]['label'].iloc[0] for sample in unique_samples}
unique_sample_array = np.array(list(unique_samples))
unique_label_array = np.array([sample_labels[sample] for sample in unique_sample_array])

# Split the samples (not individual spectra) using k-fold
fold_indices = list(kfold.split(unique_sample_array, unique_label_array))

# For each fold, use sample_dependent_split to create and save the train/test datasets
for i, (train_idx, test_idx) in enumerate(fold_indices, 1):
    # Get the sample IDs for this fold
    train_samples = unique_sample_array[train_idx]
    test_samples = unique_sample_array[test_idx]
    
    # Create a temporary dataframe with the sample_id column
    fold_df = df.copy()
    
    # Create train and test masks based on sample_id
    train_mask = fold_df['sample_id'].isin(train_samples)
    test_mask = fold_df['sample_id'].isin(test_samples)
    
    # Extract train and test data
    X_train = data_x.loc[train_mask]
    y_train = data_y.loc[train_mask]
    X_test = data_x.loc[test_mask]
    y_test = data_y.loc[test_mask]
    
    print(f"Fold {i}:")
    print(f"  Training set: {len(X_train)} spectra from {len(train_samples)} samples")
    print(f"  Test set: {len(X_test)} spectra from {len(test_samples)} samples")
    
    # Save to CSV
    train_concat = pd.concat([y_train, X_train], axis=1)
    test_concat = pd.concat([y_test, X_test], axis=1)
    train_filepath = os.path.join(path_for_saving, f"train_{i:02d}.csv")
    test_filepath = os.path.join(path_for_saving, f"test_{i:02d}.csv")
    train_concat.to_csv(train_filepath, index=False)
    test_concat.to_csv(test_filepath, index=False)

# Initialize Logistic Regression model within a pipeline
clf_cv = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=123))

# Grid Search parameters
search_params = {
    'logisticregression__C': [0.01, 0.05, 0.1, 0.5, 1],  # Regularization parameter
    'logisticregression__max_iter': [1000, 1250, 1350, 1450, 1500, 1750, 2000],  # Maximum number of iterations
    'logisticregression__random_state': [123]
}

# Grid search setting up
gs = GridSearchCV(clf_cv, search_params, cv=5, verbose=True, n_jobs=-1)

# Results storage
fold_results = []

# Perform a grid search for each data set
for i in ranges:
    print(f"Running grid search for fold {i}")
    
    # Load the training data for this fold
    train_filepath = os.path.join(path_for_saving, f"train_{i:02d}.csv")
    train = pd.read_csv(train_filepath)
    train_x = train.drop(['label'], axis=1)
    train_y = train['label']
    
    # Run the grid search on this fold's training data
    gs.fit(train_x, train_y)
    
    # Get the best model and its parameters
    best_model = gs.best_estimator_
    best_params = gs.best_params_
    best_cv_score = gs.best_score_
    
    print(f"Best parameters for fold {i}:")
    print(best_model)
    print(f"Best CV score: {best_cv_score:.4f}")
    
    # Test on the held-out test set for this fold
    test_filepath = os.path.join(path_for_saving, f"test_{i:02d}.csv")
    test = pd.read_csv(test_filepath)
    test_x = test.drop(['label'], axis=1)
    test_y = test['label']
    
    # Get test set performance
    test_score = best_model.score(test_x, test_y)
    y_pred = best_model.predict(test_x)
    
    # Calculate per-class metrics for this fold
    from sklearn.metrics import classification_report, confusion_matrix
    class_report = classification_report(test_y, y_pred, output_dict=True)
    conf_mat = confusion_matrix(test_y, y_pred)
    
    # Store results for this fold
    fold_results.append({
        'fold': i,
        'best_model': best_model,
        'best_params': best_params,
        'cv_score': best_cv_score,
        'test_score': test_score,
        'classification_report': class_report,
        'confusion_matrix': conf_mat
    })
    
    print(f"Test score: {test_score:.4f}")
    print(f"Classification Report:")
    print(classification_report(test_y, y_pred))
    print("-" * 50)

# Calculate and print overall results (mean ± SD)
cv_scores = [res['cv_score'] for res in fold_results]
test_scores = [res['test_score'] for res in fold_results]

print("\n===== OVERALL RESULTS =====")
print(f"Cross-validation Score: {np.mean(cv_scores):.4f} ± {np.std(cv_scores):.4f}")
print(f"Test Score: {np.mean(test_scores):.4f} ± {np.std(test_scores):.4f}")

# Find the most frequently selected hyperparameters
from collections import Counter
c_values = [res['best_params']['logisticregression__C'] for res in fold_results]
max_iter_values = [res['best_params']['logisticregression__max_iter'] for res in fold_results]

most_common_c = Counter(c_values).most_common(1)[0][0]
most_common_max_iter = Counter(max_iter_values).most_common(1)[0][0]

print("\nMost frequently selected hyperparameters:")
print(f"C: {most_common_c}")
print(f"max_iter: {most_common_max_iter}")

# The final best hyperparameters
print("\nRecommended final model configuration:")
print(f"Pipeline(steps=[('standardscaler', StandardScaler()),")
print(f"                ('logisticregression',")
print(f"                 LogisticRegression(C={most_common_c}, max_iter={most_common_max_iter}, random_state=123))])")