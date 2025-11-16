from sklearn.model_selection import StratifiedKFold, LeaveOneOut, ShuffleSplit
from sklearn.utils import resample
from sklearn.metrics import confusion_matrix
import itertools
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import label_binarize, StandardScaler
from sklearn.metrics import roc_curve, auc, classification_report, accuracy_score
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import confusion_matrix
from sklearn.metrics import recall_score

"""Python file that finds the best Logreg model and saves it to be used in the doctors file and also performs validation techniques to check the accuracy of the model"""


# The code below reads through all the data and creates the master dataframe that contains all the data
# initialising location paths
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
species = ['Bone' 'Bone marrow' 'Fat' 'Muscle']

# Initialize the LR model pipeline with best parameters which we achieved after gridsearch earlier
clf_cv = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=1000, random_state=123))

"""now we will perfrom validation techniques to check the accuracy of the model"""
# Stratified K-Fold Cross-Validation
skf = StratifiedKFold(n_splits=5, random_state=123, shuffle=True)
accuracy_skf = []

for train_index, test_index in skf.split(X, y):
    X_train, X_test = X.iloc[train_index], X.iloc[test_index]
    y_train, y_test = y.iloc[train_index], y.iloc[test_index]
    clf_cv.fit(X_train, y_train)
    predictions = clf_cv.predict(X_test)
    accuracy_skf.append(accuracy_score(y_test, predictions))

# Leave-One-Out Cross-Validation (LOOCV)
loo = LeaveOneOut()
confusion_matrices_loo = []

accuracy_loo = []
for train_index, test_index in loo.split(X):
    X_train, X_test = X.iloc[train_index], X.iloc[test_index]
    y_train, y_test = y.iloc[train_index], y.iloc[test_index]
    clf_cv.fit(X_train, y_train)
    predictions = clf_cv.predict(X_test)
    accuracy_loo.append(accuracy_score(y_test, predictions))



# Repeated Random Subsampling
ss = ShuffleSplit(n_splits=10, test_size=0.25, random_state=123)
accuracy_ss = []
for train_index, test_index in ss.split(X):
    X_train, X_test = X.iloc[train_index], X.iloc[test_index]
    y_train, y_test = y.iloc[train_index], y.iloc[test_index]
    clf_cv.fit(X_train, y_train)
    predictions = clf_cv.predict(X_test)
    accuracy_ss.append(accuracy_score(y_test, predictions))
    



# Bootstrap Methods
n_iterations = 1000
size = int(len(X) * 0.50)
accuracy_bootstrap = []
for i in range(n_iterations):
    X_train, y_train = resample(X, y, n_samples=size)
    X_test, y_test = X.loc[~X.index.isin(X_train.index)], y.loc[~y.index.isin(y_train.index)]
    clf_cv.fit(X_train, y_train)
    predictions = clf_cv.predict(X_test)
    accuracy_bootstrap.append(accuracy_score(y_test, predictions))

# Output the average accuracy for each method
print("Average accuracy (Stratified K-Fold):", np.mean(accuracy_skf))
print("Average accuracy (LOOCV):", np.mean(accuracy_loo))
print("Average accuracy (Repeated Random Subsampling):", np.mean(accuracy_ss))
print("Average accuracy (Bootstrap):", np.mean(accuracy_bootstrap))

"""Normal training process with 80/20 split"""

data = reshaped_data
X = data.drop(['label'], axis=1)
y = data['label']


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# train the model on the training data
clf_cv.fit(X_train,y_train)

#run predictions on the entire dataset
predictions = clf_cv.predict(X)

# Generate a classification report to see performance metrics
report = classification_report(y, predictions)
print("Classification Report for:\n", report)

# Generate confusion matrix
conf_matrix = confusion_matrix(y, predictions)
print("Confusion Matrix:\n", conf_matrix)

# Generate the accuracy of the model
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

# Calculate average of sensitivities across all classes
macro_sensitivity = np.mean(sensitivities)
print(f"sensitivity: {macro_sensitivity}")


class_count = cm.shape[0]  # Number of classes
specificities = []

for i in range(class_count):
    # True Negatives are all the cells not in the row and not in the column of class i
    tn = cm[~(i==np.arange(class_count))][:, ~(i==np.arange(class_count))].sum()
    # False Positives are all the cells in the column i except the cell at row i
    fp = cm[~(i==np.arange(class_count)), i].sum()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    specificities.append(specificity)

# Calculate average of specificities across all classes
macro_specificity = sum(specificities) / len(specificities)
print("Specificity:", macro_specificity)

#save the particular logistic regresion model so we can use it in doctors file
from joblib import dump
path ='/scratch/mk8328/commented/LogReg/log_reg_model.joblib'
dump(clf_cv, path)


# The code below plots the ROC curve
data = reshaped_data
X = data.drop(['label'], axis=1)
y = data['label']

# The chunk of code below basically creates the ROC curve for the Linear regression model
# Binarizing the labels for multi-class ROC curve analysis
y_bin = label_binarize(y, classes=np.unique(y))
n_classes = y_bin.shape[1]

# Preparing for ROC curve analysis
tprs = []
aucs = []
mean_fpr = np.linspace(0, 1, 100)

# Plotting
fig, ax = plt.subplots()

# Compute and plot ROC curve for each class
for i in range(n_classes):
    classifier = SVC(degree=2, kernel='linear', C=0.01, gamma=1, probability=True, random_state=123)
    X_train, X_test, y_train, y_test = train_test_split(X, y_bin[:, i], test_size=0.2, random_state=123)
    classifier.fit(X_train, y_train)
    y_score = classifier.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_score)
    roc_auc = auc(fpr, tpr)
    aucs.append(roc_auc)
    interp_tpr = np.interp(mean_fpr, fpr, tpr)
    interp_tpr[0] = 0.0
    tprs.append(interp_tpr)

    ax.plot(fpr, tpr, lw=2, alpha=0.3, label=f'ROC curve of class {i} (AUC = {roc_auc:.2f})')

# Plotting the mean ROC curve
mean_tpr = np.mean(tprs, axis=0)
mean_tpr[-1] = 1.0
mean_auc = auc(mean_fpr, mean_tpr)
std_auc = np.std(aucs)
ax.plot(mean_fpr, mean_tpr, color='b',
        label=r'Mean ROC (AUC = %0.2f $\pm$ %0.2f)' % (mean_auc, std_auc),
        lw=2, alpha=.8)

ax.plot([0, 1], [0, 1], linestyle='--', lw=2, color='r', label='Chance', alpha=.8)
ax.set(xlim=[-0.05, 1.05], ylim=[-0.05, 1.05], title="Receiver Operating Characteristic for Multi-Class")
ax.legend(loc="lower right")
fig.savefig('/scratch/mk8328/commented/LogReg/Lr-ROC-MEAN-CURVE.png', dpi=300) 
plt.show()