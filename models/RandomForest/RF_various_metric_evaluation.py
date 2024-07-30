# Create models using the parameters selected by grid search
# Export feature importance, confusion matrix array and class probability for each train-test set
# Calculate the score for each set
# Visualize confusion matrix
# OOB error rate

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from collections import OrderedDict
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import matplotlib.pyplot as plt
import itertools
from collections import OrderedDict
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier


path_for_saving = "/scratch/mk8328/bioengg/ps10-samples/"

# The Ideal Rf classifier we found during grid trial from the file grid_trial.py
clf = RandomForestClassifier(max_features=40, n_estimators=250, random_state=123)

# Export the feature importance as CSV file for each set
# Export the confusion matrix array as numpy array for each set
# Export the class probability as CSV file for each set


# Calculating Feature importance,confusion matrix and class probability for all datasets we creatd earlier (10 split)
# Calculate the accuracy score for each set
ranges = range(1,11)
score_all=['']*11
for i in ranges:
    train = pd.read_csv(path_for_saving+"train_"+"%02.f"%(i)+".csv")
    train_x = train.drop(['label'], axis=1)
    train_y = train['label']
    test = pd.read_csv(path_for_saving+"test_"+"%02.f"%(i)+".csv")
    test_x = test.drop(['label'], axis=1)
    test_y = test['label']
    clf.fit(train_x, train_y)
    # feature importances export
    FN =list(train_x.columns)
    IF = list(zip(clf.feature_importances_,FN))
    impFeat = pd.DataFrame(IF,columns=["Importance","Feature_Name"])
    impFeat.to_csv(path_for_saving+"IF_"+"%02.f"%(i)+".csv")
    # for confusion matrix, make array
    y_pred = clf.predict(test_x)
    conf_mat = confusion_matrix(test_y, y_pred, labels =['Bone','Bone marrow','Fat','Muscle'])
                                # Sorting Classes. Sort in the specified order.
    np.save(path_for_saving+"model_array_"+"%02.f"%(i), conf_mat)
    # class probability export
    classproba = pd.DataFrame(clf.predict_proba(test_x), columns=clf.classes_)
    classproba = pd.concat([test_y,classproba],axis=1)
    classproba.to_csv(path_for_saving+"predict_proba_"+"%02.f"%(i)+".csv")
    # for score
    score_all[i] = clf.score(test_x, test_y)
    report = classification_report(test_y, y_pred)
    print(report)

score_all.pop(0)
print(score_all)
print(np.mean(score_all))
print(np.std(score_all))


# Check the array
# The order of the classes will be in the order in which you sorted them earlier
print(np.load(path_for_saving+'model_array_01.npy'))

# Import the arrays
model_array_01 = np.load(path_for_saving+'model_array_01.npy')
model_array_02 = np.load(path_for_saving+'model_array_02.npy')
model_array_03 = np.load(path_for_saving+'model_array_03.npy')
model_array_04 = np.load(path_for_saving+'model_array_04.npy')
model_array_05 = np.load(path_for_saving+'model_array_05.npy')
model_array_06 = np.load(path_for_saving+'model_array_06.npy')
model_array_07 = np.load(path_for_saving+'model_array_07.npy')
model_array_08 = np.load(path_for_saving+'model_array_08.npy')
model_array_09 = np.load(path_for_saving+'model_array_09.npy')
model_array_10 = np.load(path_for_saving+'model_array_10.npy')
model_array_sum = model_array_01 + model_array_02 + model_array_03 + model_array_04 + model_array_05 + model_array_06 + model_array_07 + model_array_08 + model_array_09 + model_array_10
print(model_array_sum)


# Setting for visualization of the confusion matrix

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
    plt.savefig(path_for_saving+'confusion_matrix.png')

# Plot the confusion matrix
species = ['Bone' 'Bone marrow' 'Fat' 'Muscle']
plot_confusion_matrix(model_array_sum, species)



##Code to generate the OOB error rate
RANDOM_STATE = 123

plt.figure(figsize=(10, 8))
ranges = range(1,11)
# Range of `n_estimators` values to explore.
min_estimators = 1
max_estimators = 500
for j in ranges:
    train = pd.read_csv(path_for_saving+"train_"+"%02.f"%(j)+".csv")
    X = train.drop(['label'], axis=1)
    y = train['label']
    ensemble_clfs = [
        (
            "RandomForestClassifier, max_features='sqrt'",
            RandomForestClassifier(
                warm_start=True,
                oob_score=True,
                max_features="sqrt",
                random_state=RANDOM_STATE,
            ),
        ),
        (
            "RandomForestClassifier, max_features='log2'",
            RandomForestClassifier(
                warm_start=True,
                max_features="log2",
                oob_score=True,
                random_state=RANDOM_STATE,
            ),
        ),
        (
            "RandomForestClassifier, max_features=None",
            RandomForestClassifier(
                warm_start=True,
                max_features=None,
                oob_score=True,
                random_state=RANDOM_STATE,
            ),
        ),
    ]

    # Map a classifier name to a list of (<n_estimators>, <error rate>) pairs.
    error_rate = OrderedDict((label, []) for label, _ in ensemble_clfs)

    for label, clf in ensemble_clfs:
        for i in range(min_estimators, max_estimators + 1, 5):
            clf.set_params(n_estimators=i)
            clf.fit(X, y)
            print(i)
            # Record the OOB error for each `n_estimators=i` setting.
            oob_error = 1 - clf.oob_score_
            error_rate[label].append((i, oob_error))

    # Generate the "OOB error rate" vs. "n_estimators" plot.
    for label, clf_err in error_rate.items():
        xs, ys = zip(*clf_err)
        plt.plot(xs, ys, label=label)

plt.xlim(min_estimators, max_estimators)
plt.xlabel("n_estimators")
plt.ylabel("OOB error rate")
plt.legend(loc="upper right")
plt.savefig(path_for_saving+'OOB_error and N Estimators.png')
plt.show()




RANDOM_STATE = 123
for j in ranges:
    train = pd.read_csv(path_for_saving+"train_"+"%02.f"%(j)+".csv")
    X = train.drop(['label'], axis=1)
    y = train['label']

    ensemble_clfs = [
       ("RandomForestClassifier, max_features=sqrt",
           RandomForestClassifier(warm_start=True, oob_score=True,
                                  max_features='sqrt',
                                  random_state=RANDOM_STATE)),
    ]

    # Map a classifier name to a list of (<n_estimators>, <error rate>) pairs.
    error_rate = OrderedDict((label, []) for label, _ in ensemble_clfs)

    # Range of `n_estimators` values to explore.
    min_estimators = 1
    max_estimators = 500
    number=[]
    for label, clfs in ensemble_clfs:
        for i in range(min_estimators, max_estimators + 1):
            clfs.set_params(n_estimators=i)
            clfs.fit(X, y)


            # Record the OOB error for each `n_estimators=i` setting.
            oob_error = 1 - clfs.oob_score_
            error_rate[label].append(oob_error)
            a = i
            number.append(a)
    error_rate = pd.DataFrame(error_rate)
    number = pd.DataFrame(number)
    error_rate = pd.concat([number, error_rate],axis=1)
    error_rate = error_rate.rename(columns = {0: 'No of Tree'})
    print(error_rate)

    error_rate.to_csv(path_for_saving+"error_rate_"+"%02.f"%(j)+".csv")