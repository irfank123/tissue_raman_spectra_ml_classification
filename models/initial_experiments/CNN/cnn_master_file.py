import numpy as np
import pandas as pd
import os
import tensorflow as tf
import time
import seaborn as sns
import joblib
import matplotlib.pyplot as plt
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Flatten, Dense, Dropout
from tensorflow.keras.callbacks import ModelCheckpoint
from sklearn.metrics import confusion_matrix, classification_report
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

"""MASTER SCRIPT FOR DEEP LEARNING MODEL TRAINING AND FEATURE IMPORTANCE ANALYSIS"""
"""This script is used to train a Convolutional Neural Network (CNN) model on Raman spectroscopy data and then performed feature importance and other analysis"""

#store the time at which the script started running
start_time = time.time() 

""" Data Retrival and Preprocessing Phase """
#main_data_path = "/Users/irfank/Downloads/Data for ML_most recent"
#main_data_path = "/Users/irfank/Downloads/Data for ML_most recent"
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

""" Now we will preparing the data to run on the DL model """

# Extract features and labels
X = dataa.drop(['label'], axis=1).values
y = dataa['label'].values
print(X)
print(y)

# Convert labels to integers and then to one-hot encoding
encoder = OneHotEncoder(sparse=False)
y_encoded = encoder.fit_transform(y.reshape(-1, 1))  # Reshape y to be 2D


# We split the data first using the train_test_split function and then apply the scaler function onto it 
X_train_pre, X_test_pre, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)

#scaling
scaler = StandardScaler()
scaler.fit(X_train_pre)
X_train = scaler.fit_transform(X_train_pre)
X_test = scaler.transform(X_test_pre)


# Reshape the data to fit the model input, adding an extra dimension for channels
# For Conv1D, input shape should be (batch_size, steps, channels/input_features)
# Reshape the data to fit the model input, adding an extra dimension for channels
# This step is specific to models that expect a specific input shape, such as Conv1D in Keras
X_train = np.expand_dims(X_train, axis=2)
X_test = np.expand_dims(X_test, axis=2)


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


# Function to create and train the Conv 1d Deep Learning model with n number of layers
def create_and_train_model(X_train, y_train, X_test, y_test, num_conv_layers, path):
    # Initialize a Sequential model
    model = Sequential([
        # First convolutional layer with 64 filters, kernel size 3, and ReLU activation
        # The input shape is set to (features, channels) which for 1D conv is (data points, 1)
        Conv1D(filters=64, kernel_size=3, activation='relu', input_shape=(X_train.shape[1], 1)),
        # Pooling layer to reduce dimensionality and prevent overfitting
        MaxPooling1D(pool_size=2),
        # Dropout layer to randomly set input units to 0 at each update during training time, which helps prevent overfitting
        Dropout(0.5)
    ])
    # Add additional convolutional layers based on the num_conv_layers parameter
    for _ in range(1, num_conv_layers):
        # Convolutional layer with progressively increasing number of filters
        model.add(Conv1D(filters=64 * 2 ** _, kernel_size=3, activation='relu'))
        # Pooling layer after each convolutional laye
        model.add(MaxPooling1D(pool_size=2))
        # Dropout layer after each pooling layer
        model.add(Dropout(0.5))
    # Flatten layer to convert the data into a 1D array for inputting to the dense layers
    model.add(Flatten())
    # Dense layer for learning non-linear combinations of the features
    model.add(Dense(128, activation='relu'))
    # Output layer with softmax activation to get probabilities for each class
    model.add(Dense(y_train.shape[1], activation='softmax'))
    # Compile the model with Adam optimizer and categorical crossentropy as the loss function
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    # Path to save the best model found during training
    checkpoint_path = f'{path}best_model_{num_conv_layers}_layers.keras'
    # Callback to save the model at the epoch where validation accuracy is maximized
    checkpoint = ModelCheckpoint(checkpoint_path, save_best_only=True, monitor='val_accuracy', mode='max')
    # Train the model with fixed number of epochs, batch size and a validation split for early stopping
    history = model.fit(X_train, y_train, epochs=5000, batch_size=32, validation_split=0.30, callbacks=[checkpoint], verbose=2)
    
    # Load the best model
    model.load_weights(checkpoint_path)
    
    # Predict on the test set and evaluate
    y_pred = model.predict(X_test)
    y_pred_classes = np.argmax(y_pred, axis=1)
    y_true = np.argmax(y_test, axis=1)
    
    #generate a confusion matrix and classification report
    conf_mat = confusion_matrix(y_true, y_pred_classes)
    class_report = classification_report(y_true, y_pred_classes)
    
    #printing out the confusin matrix and the classsification report of the model.
    print(f"\nConfusion Matrix with {num_conv_layers} Conv1D layers:\n{conf_mat}")
    print(f"\nClassification Report with {num_conv_layers} Conv1D layers:\n{class_report}")
    
    best_val_accuracy = max(history.history['val_accuracy'])

    #Printing out the specificity and sensitivity of the model.
    sensitivity, specificity = compute_metrics(conf_mat)
    print(f"\nConfusion Matrix:\n{conf_mat}")
    print(f"Sensitivity: {sensitivity:.3f}")
    print(f"Specificity: {specificity:.3f}")
   
    #saving the best model
    model.save(f'{path}deep_model_with_{num_conv_layers}_layers.h5')
    
    return model,history,best_val_accuracy

"""Train models with different numbers of Conv1D layers"""
# Dictionary to store training histories
histories = {}
path = "/scratch/mk8328/Finale_DL/"

#initializing variables
best_model = None
best_accuracy = 0
best_history = None
best_num_layers = 0  # Variable to store the number of layers in the best model
model_details = {}

# Train and evaluate models with different numbers of Conv1D layers
for num_layers in [1, 2, 3, 4, 5, 6, 7]:
    print(f"\nTraining model with {num_layers} Conv1D layers...")
    model, history, val_accuracy = create_and_train_model(X_train, y_train, X_test, y_test, num_layers, path)
    histories[f"{num_layers} layers"] = history
    model_details[num_layers] = {'model': model, 'history': history, 'accuracy': val_accuracy}

# prints out thee details of all best models from each layer
print(model_details)

#Stores all validation accuracy in dictionary and then mean deviation analysis is done
dict_store={}
for label, history in histories.items():
    dict_store[label] = history.history['val_accuracy']
    print(dict_store)
data=dict_store

# Calculate mean, standard deviation, minimum, median, and percentage of 1.0 scores for each layer configuration
stats = {}
for key, values in data.items():
    mean = np.mean(values)
    std_dev = np.std(values)
    minimum = np.min(values)
    median = np.median(values)
    percent_max = (values.count(1.0) / len(values)) * 100  # percentage of maximum scores (1.0)
    
    stats[key] = {
        'mean': mean,
        'std_dev': std_dev,
        'minimum': minimum,
        'median': median,
        'percent_max': percent_max
    }

# the calculated statistics are printed out
print(stats)

# Finding the key with the highest mean and then the least standard deviation
best_key = None
best_mean = -np.inf
best_std_dev = np.inf
for key, value in stats.items():
    if value['mean'] > best_mean or (value['mean'] == best_mean and value['std_dev'] < best_std_dev):
        best_mean = value['mean']
        best_std_dev = value['std_dev']
        best_key = key

print(f"The best layer configuration is {best_key} with a mean of {best_mean} and a standard deviation of {best_std_dev}")
key_val = best_key[0]

# Function to plot model accuracies - Training accuracy and Validation Accuracy
def plot_histories(histories, save_path):
    plt.figure(figsize=(10, 5))
    for label, history in histories.items():
        plt.plot(history.history['accuracy'], label=f'Train Accuracy ({label})')
        plt.plot(history.history['val_accuracy'], label=f'Validation Accuracy ({label})', linestyle="--")
    plt.title('Model Accuracy by Number of Conv1D Layers')
    plt.ylabel('Accuracy')
    plt.xlabel('Epoch')
    plt.legend()
    # Save the figure
    plt.show()
    plt.savefig(save_path)
    plt.close()  # Close the plot to free up memory

# Function to plot model accuracies as plotly graph- Training accuracy and Validation Accuracy
def plot_histories_p(histories, save_path):
    # Create a Plotly figure
    fig = go.Figure()

    # Add traces for train and validation accuracy for each layer count
    for label, history in histories.items():
        fig.add_trace(go.Scatter(
            x=list(range(len(history.history['accuracy']))),
            y=history.history['accuracy'],
            name=f'Train Accuracy ({label})',
            mode='lines'
        ))
        fig.add_trace(go.Scatter(
            x=list(range(len(history.history['val_accuracy']))),
            y=history.history['val_accuracy'],
            name=f'Validation Accuracy ({label})',
            mode='lines',
            line=dict(dash='dash')
        ))

    # Set the plot layout
    fig.update_layout(
        title='Model Accuracy by Number of Conv1D Layers',
        xaxis_title='Epoch',
        yaxis_title='Accuracy',
        legend_title='Legend',
        template='plotly_white'
    )

    # Show the plot
    fig.show()

    # Save the figure as HTML file
    fig.write_html(save_path)

# Function to plot model accuracies in eps format - Training accuracy and Validation Accuracy
def plot_histories(histories, save_path):
    plt.figure(figsize=(10, 5))
    for label, history in histories.items():
        plt.plot(history.history['accuracy'], label=f'Train Accuracy ({label})')
        plt.plot(history.history['val_accuracy'], label=f'Validation Accuracy ({label})', linestyle="--")
    plt.title('Model Accuracy by Number of Conv1D Layers')
    plt.ylabel('Accuracy')
    plt.xlabel('Epoch')
    plt.legend()
    
    # Show the figure before saving
    plt.show()
    
    # Save the figure in EPS format
    plt.savefig(save_path, format='eps')
    
    # Close the plot to free up memory
    plt.close()


save_path = "/scratch/mk8328/Finale_DL/eps_accuracyplot.eps"
plot_histories(histories, save_path)

save_path = "/scratch/mk8328/Finale_DL/f_accuracyplot.jpg"
plot_histories(histories, save_path)

save_path_p ="/scratch/mk8328/Finale_DL/plot_p_2.html"
plot_histories_p(histories, save_path_p)

#loading the path of the best model
saved_model_path = f'{path}deep_model_with_{key_val}_layers.h5'

"""Running a k-fold on the best deep learning model we achieved"""
n_splits = 5
kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)

#initializing variables
accuracies = []
sensitivities = []
specificities = []

for train_index, test_index in kf.split(X):
    # Load a fresh copy of the pre-trained model
    model_clone = load_model(saved_model_path)

    X_train, X_test = X[train_index], X[test_index]
    y_train, y_test = y_encoded[train_index], y_encoded[test_index]

    # Scale features
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Reshape for Conv1D input
    X_train_reshaped = np.expand_dims(X_train_scaled, axis=2)
    X_test_reshaped = np.expand_dims(X_test_scaled, axis=2)

    # Fit the model
    model_clone.fit(X_train_reshaped, y_train, epochs=5000, batch_size=32, verbose=1) 

    # Make predictions
    y_pred_probs = model_clone.predict(X_test_reshaped)
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = np.argmax(y_test, axis=1)

    # Evaluate the model
    _, accuracy = model_clone.evaluate(X_test_reshaped, y_test, verbose=0)
    accuracies.append(accuracy)
    
    # Calculate sensitivity and specificity
    conf_mat = confusion_matrix(y_true, y_pred)
    sensitivity, specificity = compute_metrics(conf_mat)
    print(train_index)
    print(f"\nConfusion Matrix:\n{conf_mat}")
    print(f"Sensitivity: {sensitivity:.3f}")
    print(f"Specificity: {specificity:.3f}")
    sensitivities.append(sensitivity)
    specificities.append(specificity)
    

# Print final results
print("K-Fold Accuracies:", accuracies)
print("Average K-Fold Accuracy:", np.mean(accuracies))
print("K-Fold Sensitivities:", sensitivities)
print("Average K-Fold Sensitivity:", np.mean(sensitivities))
print("K-Fold Specificities:", specificities)
print("Average K-Fold Specificity:", np.mean(specificities))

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

print("KFOLD done!")

# function to print generate the feature importance maps
def compute_feature_importance(model, input_data):
    """
    Computes the full-gradient feature importance map for a given model and input.

    Args:
    model: Trained Keras model.
    input_data: Input data (spectra) to the model, expected as a NumPy array or TensorFlow tensor.

    Returns:
    importance_map: Computed feature importance map.
    """
    # Ensure input_data is a TensorFlow tensor
    if not isinstance(input_data, tf.Tensor):
        input_data = tf.convert_to_tensor(input_data, dtype=tf.float32)
    
    with tf.GradientTape() as tape:
        tape.watch(input_data)
        predictions = model(input_data, training=False)  # Forward pass

    # Compute gradients of outputs with respect to input
    gradients = tape.gradient(predictions, input_data)

    # Compute the importance map
    # Here, we use the absolute value of gradients as a measure of importance
    importance_map = tf.abs(gradients).numpy()

    return importance_map

# loading the best model to generate the feature importance
model_clone = load_model(saved_model_path)

# Calculate feature importance for each tissue type in test data
feature_importances = {}
for tissue in dataa['label'].unique():
    subset = dataa[dataa['label'] == tissue]
    features_preprocessed, labels_preprocessed = preprocess_data(subset, encoder, scaler)
    importance = compute_feature_importance(model_clone, features_preprocessed)
    feature_importances[tissue] = np.mean(importance, axis=0)  # Aggregate over all samples in subset

print("Feature Importance Map Done!")

# Basically aggregates all feature importance values into one graph
# Aggregate feature importances across all tissue types
overall_importance = np.mean([importances for importances in feature_importances.values()], axis=0)
print("Overall Feature Importance across all tissues:")
print(overall_importance)


# Extract wavenumbers from the DataFrame headers
wavenumbers = dataa.columns[1:]  

# Convert to numpy array if not already in suitable format
wavenumbers = np.array(wavenumbers, dtype=float)

"""Plotting the Graphs of Feature importances and also generating the respective csv files"""

sns.set_theme(style="whitegrid")
# Plotting feature importance for each tissue
plt.figure(figsize=(14, 8))
for tissue in feature_importances.keys():
    plt.plot(wavenumbers, feature_importances[tissue], label=f'{tissue} Importance')
plt.title('Feature Importance by Tissue Type')
plt.xlabel('Wavenumber')
plt.ylabel('Importance')
plt.legend()
plt.savefig('/scratch/mk8328/Finale_DL/tissue_type_importance_wavenumbers.png')
plt.show()

# Plotting aggregated feature importance
plt.figure(figsize=(14, 6))
plt.plot(wavenumbers, overall_importance, color='red', marker='o', linestyle='-', linewidth=2, markersize=5)
plt.title('Overall Feature Importance Across All Tissues')
plt.xlabel('Wavenumber')
plt.ylabel('Importance')
plt.grid(True)
plt.savefig('/scratch/mk8328/Finale_DL/overall_importance_wavenumbers.png')
plt.show()

# Plotting individual feature importances
for tissue in feature_importances.keys():
    plt.figure(figsize=(14, 8))
    plt.plot(wavenumbers, feature_importances[tissue], label=f'{tissue} Importance')
    plt.title('Feature Importance by Tissue Type')
    plt.xlabel('Wavenumber')
    plt.ylabel('Importance')
    plt.legend()
    plot_path = f'/scratch/mk8328/Finale_DL/{tissue}_importance_wavenumbers.png'
    plt.savefig(plot_path)
    plt.close()  # Close the figure to free up memory
    print(f"Saved plot for {tissue} to {plot_path}")

# Saving feature importances to CSV files for each tissue
for tissue, importance in feature_importances.items():
    # Create a DataFrame with wavenumbers and importance data
    df = pd.DataFrame({
        'Wavenumber': wavenumbers,
        'Importance': importance.flatten()  # Flatten in case the array is 2D
    })
    
    # Define file path for the CSV
    csv_path = f'/scratch/mk8328/Finale_DL/{tissue}_feature_importances.csv'
    
    # Save DataFrame to CSV
    df.to_csv(csv_path, index=False)
    print(f"Saved feature importances for {tissue} to {csv_path}")



"""Running the best deep learning model on the entire dataset"""
#Retrieving the model
model_f = load_model(saved_model_path)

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

#saves the scaler function that was used to train the best_model
save_scaler_path =  f'{path}cnn_model_scaler_function.save'
joblib.dump(scaler, save_scaler_path)

#saves the encoder that was used to train the best_model
save_encoder_path =  f'{path}cnn_model_encoder_function.save'
joblib.dump(encoder, save_encoder_path)