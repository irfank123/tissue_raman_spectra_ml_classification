import itertools
import os
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import confusion_matrix
from sklearn.feature_selection import RFE
from sklearn.inspection import permutation_importance
import matplotlib.pyplot as plt
from sklearn.preprocessing import label_binarize, StandardScaler
from sklearn.metrics import roc_curve, auc, classification_report, accuracy_score
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.pipeline import make_pipeline


path_for_saving = "/scratch/mk8328/bioengg/SVM_testing/"

#function defintion for plotting confusion matrix.
def plot_confusion_matrix(cm, classes, normalize=False, title='Confusion matrix', cmap=plt.cm.Blues):
    """
    This function prints and plots the confusion matrix.
    Normalization can be applied by setting `normalize=True`.
    """
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        print("Normalized confusion matrix")
    else:
        print('Confusion matrix, without normalization')
    print(cm)
    plt.imshow(cm, interpolation='nearest', cmap=cmap)
    plt.title(title)
    plt.colorbar()
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=45)
    plt.yticks(tick_marks, classes)
    fmt = '.2f' if normalize else 'd'
    thresh = cm.max() / 2.
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        plt.text(j, i, format(cm[i, j], fmt),
                 horizontalalignment="center",
                 color="white" if cm[i, j] > thresh else "black")
    plt.tight_layout()
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.savefig(path_for_saving+'SVM_confusion_matrix.png')


# Instantiate the SVM classifier with chosen hyperparameters which we got from the gridsearch
clf = SVC(degree=2, kernel='linear', C=0.01, gamma=1, probability=True, random_state=123)


# Calculate the accuracy score and permutation feature importance for each set
ranges = range(1, 11)
score_all = [''] * 11

# Define the number of folds for k-fold validation
k = 10  # Example: 10-fold cross-validation
kf = KFold(n_splits=k, shuffle=True, random_state=123)

# Initialize an array to store the accuracy scores
accuracy_scores = []

# the main for loop laods all the splitted datasets from svm_grid_trial.py file and then performs k fold on each inidviuddual data set.
#so we basically have 100 small datasets
for i in ranges:
    # Load your datasets
    train = pd.read_csv(path_for_saving + f"train_{i:02d}.csv")
    train_x = train.drop(['label'], axis=1)
    train_y = train['label']
    test = pd.read_csv(path_for_saving + f"test_{i:02d}.csv")
    test_x = test.drop(['label'], axis=1)
    test_y = test['label']
    # Test on the separate test set
    clf.fit(train_x, train_y)
    y_pred = clf.predict(test_x)
    test_conf_mat = confusion_matrix(test_y, y_pred)
    np.save(path_for_saving + f"model_test_array_{i:02d}", test_conf_mat)

    # Class probability export for test set
    classproba = pd.DataFrame(clf.predict_proba(test_x))
    classproba = pd.concat([test_y, classproba], axis=1)
    classproba.to_csv(path_for_saving + f"predict_proba_test_{i:02d}.csv", index=False)

    # Accuracy score for test set
    test_score = accuracy_score(test_y, y_pred)
    score_all[i] = test_score
    report = classification_report(test_y, y_pred)
    print(report)

    # # Permutation Feature Importance
    # result = permutation_importance(clf, test_x, test_y, n_repeats=10, random_state=123, n_jobs=-1)
    # perm_sorted_idx = result.importances_mean.argsort()
    #
    # # Print the feature importance upto 10 significant figures
    # print(f"Permutation Feature Importance for Set {i}:")
    # for idx in perm_sorted_idx[::-1]:
    #     print(f"{train_x.columns[idx]}: {result.importances_mean[idx]:.10f}")

    # Get the absolute values of the coefficients as feature importance
    top_features =20
    coefficients = clf.coef_[0]
    print(clf.coef_)
    feature_importance = coefficients
    coefg = clf.coef_.ravel()
    print("")
    print(feature_importance)
    print("")
    print(coefg)
    top_positive_coefficients = np.argsort(coefg)[-top_features:]
    top_negative_coefficients = np.argsort(coefg)[:top_features]
    top_coefficients = np.hstack([top_negative_coefficients, top_positive_coefficients])
    print(top_positive_coefficients)
    print(top_negative_coefficients)
    print(top_coefficients)
    # Assuming train_x.columns gives you the feature names
    features = train_x.columns
    for class_index, class_label in enumerate(clf.classes_):
        # Get the absolute values of the coefficients for the current class
        feature_importance = clf.coef_[class_index]

        # Create a DataFrame of feature importances for the current class
        impFeat = pd.DataFrame(list(zip(features, feature_importance)), columns=["Feature_Name", "Importance"])

        # Sort the DataFrame by the importance of features
        impFeat.sort_values(by="Importance", ascending=False, inplace=True)
        fnmae = f"split_multi_try_noscale_SVM_Linear_Feature_Importance_{class_label}_"
        impFeat.to_csv(path_for_saving + fnmae + "%02.f" % (i) + ".csv")

    # # Create a DataFrame of feature importances
    # impFeat = pd.DataFrame(list(zip(features, feature_importance)), columns=["Feature_Name", "Importance"])
    #
    # # Sort the DataFrame by the importance of features
    # impFeat.sort_values(by="Importance", ascending=False, inplace=True)
    # Apply RFE for feature ranking
    # Prints the ranking of the importance of the features. This is a better metrix to see which features contrubute more towards decision making than using Permutation Feature Importance
    if clf.kernel == 'linear':
        selector = RFE(clf, n_features_to_select=1, step=1)
        selector = selector.fit(train_x, train_y)
        ranks = selector.ranking_
        ranked_features = sorted(zip(ranks, train_x.columns), key=lambda x: x[0])
        print("Feature Ranking: ", ranked_features)

# Print average accuracy score across all folds
# print(f"Average accuracy score across all folds: {sum(accuracy_scores) / len(accuracy_scores):.6f}")

score_all.pop(0)
print(score_all)
print(np.mean(score_all))
print(np.std(score_all))

#Plotting the confusuin matrix
species = ['Bone' 'Bone marrow' 'Fat' 'Muscle']
model_array_sum = sum(np.load(path_for_saving + f"model_array_{i:02d}.npy") for i in ranges)
plot_confusion_matrix(model_array_sum, species)





print("Split work done")


# Now we finished all the Model Validation methods that involved spliting of datasets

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



#The chunk of code below basically creates the ROC curve for the SVM  model

#Binarizing the labels for multi-class ROC curve analysis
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
#uncomment the code below and paste file location where you want to save it
fig.savefig('/scratch/mk8328/bioengg/SVM_testing/SVM-ROC-MEAN-CURVE.png', dpi=300)  # Saves the figure to a file named 'my_graph.png' with high resolution
plt.show()




################
#The Code Below runs the Model on the entire dateset and produces the results in it.
#that is 80/20 split is done and the model is saved to be used in the doctors file.
################
# Separate features and target labels
X = data.drop(['label'], axis=1)
y = data['label']


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=123)  # Adjusted the test_size


# Create an SVM model with a pipeline that includes scaling and the particular paaremters
# svm_model = SVC(degree=2, kernel='linear', C=0.01, gamma=1, probability=True, random_state=123)

# Train the model

clf.fit(X_train, y_train)

# Make predictions
y_pred = clf.predict(X_test)

# Evaluate the model
svm_accuracy = accuracy_score(y_test, y_pred)
svm_classification_report = classification_report(y_test, y_pred)

print(f"Accuracy of SVM model: {svm_accuracy}")
print(f"Classification Report for SVM model:\n{svm_classification_report}")

k = 10  # Number of folds
#simple k fold to validate accuracy of model
kf = KFold(n_splits=k, shuffle=True, random_state=123)

cv_scores = cross_val_score(clf, X, y, cv=kf)

# Calculate the mean and standard deviation of the cross-validated scores
cv_mean = cv_scores.mean()
cv_std = cv_scores.std()

print(f'Cross-validated scores for each fold: {cv_scores}')
print(f'Mean CV score: {cv_mean:.3f}')
print(f'Standard deviation of CV scores: {cv_std:.3f}')


#saves the scaler function that was used to train the best_model
save_scaler_path =  f'{path_for_saving}SVM_model_point2.joblib'
joblib.dump(clf, save_scaler_path)



# Get the absolute values of the coefficients as feature importance
top_features =20
coefficients = clf.coef_[0]
print(clf.coef_)
feature_importance = coefficients
coefg = clf.coef_.ravel()
print("")
print(feature_importance)
print("")
print(coefg)
top_positive_coefficients = np.argsort(coefg)[-top_features:]
top_negative_coefficients = np.argsort(coefg)[:top_features]
top_coefficients = np.hstack([top_negative_coefficients, top_positive_coefficients])
print(top_positive_coefficients)
print(top_negative_coefficients)
print(top_coefficients)

# Assuming train_x.columns gives you the feature names
features = X_train.columns


for class_index, class_label in enumerate(clf.classes_):
    # Get the absolute values of the coefficients for the current class
    feature_importance = clf.coef_[class_index]

    # Create a DataFrame of feature importances for the current class
    impFeat = pd.DataFrame(list(zip(features, feature_importance)), columns=["Feature_Name", "Importance"])

    # Sort the DataFrame by the importance of features
    impFeat.sort_values(by="Importance", ascending=False, inplace=True)

    # Save the sorted feature importances to a CSV file, one file per class
    # Filename now includes the actual class label for clarity
    filename = f"multi_try_noscale_SVM_Linear_Feature_Importance_{class_label}.csv"
    impFeat.to_csv(path_for_saving + filename, index=False)

# Apply RFE for feature ranking ( Feature ranking is printed for the whole dataset)
if clf.kernel == 'linear':
    selector = RFE(clf, n_features_to_select=1, step=1)
    selector = selector.fit(X_train, y_train)
    ranks = selector.ranking_
    ranked_features = sorted(zip(ranks, X_train.columns), key=lambda x: x[0])
    print("Feature Ranking: ", ranked_features)