
import numpy as np
import pandas as pd
import os
import tensorflow as tf
import matplotlib.pyplot as plt
import time
import seaborn as sns
import json
from collections import defaultdict
from typing import Optional, Dict, Any, Tuple, List
import math # Needed for ceil

# Import necessary Keras layers and callbacks
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import (
    Input, Conv1D, BatchNormalization, Activation,
    MaxPooling1D, GlobalAveragePooling1D, Dense, Dropout, Flatten
)
# Callbacks needed for K-FOLD step (monitoring val_loss)
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint # Keep ModelCheckpoint for saving final model
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import traceback
import gc # Garbage collector
import joblib

# ==============================================================================
# CUSTOM LOSS FUNCTION
# ==============================================================================
@tf.keras.utils.register_keras_serializable()
class CategoricalFocalLoss(tf.keras.losses.Loss):
    def __init__(
        self,
        gamma: float = 2.0, alpha: Optional[float] = None, class_weight: Optional[dict] = None,
        from_logits: bool = False, label_smoothing: Optional[float] = None,
        reduction=tf.keras.losses.Reduction.AUTO, name='categorical_focal_loss',
    ):
        super().__init__(reduction=reduction, name=name)
        self.gamma = gamma; self.alpha = alpha; self.class_weight = class_weight
        self.from_logits = from_logits; self.label_smoothing = label_smoothing
        if self.alpha is not None and self.class_weight is not None:
            print("Warning: Both alpha and class_weight provided to FocalLoss. Check usage.")
    def call(self, y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
        if self.label_smoothing is not None and self.label_smoothing > 0:
             num_classes = tf.cast(tf.shape(y_true)[-1], dtype=tf.float32)
             y_true = y_true * (1.0 - self.label_smoothing) + (self.label_smoothing / num_classes)
        if self.from_logits:
            if y_pred.shape[-1] == 1: pred_prob = tf.nn.sigmoid(y_pred)
            else: pred_prob = tf.nn.softmax(y_pred, axis=-1)
        else: pred_prob = tf.clip_by_value(y_pred, tf.keras.backend.epsilon(), 1. - tf.keras.backend.epsilon())
        y_true = tf.cast(y_true, pred_prob.dtype)
        cross_entropy = -y_true * tf.math.log(pred_prob)
        focal_loss_per_entry = tf.pow(1.0 - pred_prob, self.gamma) * cross_entropy
        if self.alpha is not None:
            if isinstance(self.alpha, (list, tuple, np.ndarray)):
                alpha_weights = tf.constant(self.alpha, dtype=pred_prob.dtype)
                alpha_weights = tf.reshape(alpha_weights, (1,) * (len(y_true.shape) - 1) + (-1,))
                focal_loss_per_entry = alpha_weights * focal_loss_per_entry
            elif isinstance(self.alpha, float):
                alpha_tensor = y_true * self.alpha + (1 - y_true) * (1 - self.alpha)
                focal_loss_per_entry = alpha_tensor * focal_loss_per_entry
        if self.class_weight is not None:
             class_indices = tf.argmax(y_true, axis=-1)
             class_weight_tensor = tf.constant(
                 [self.class_weight.get(i, 1.0) for i in range(tf.shape(y_true)[-1])], dtype=pred_prob.dtype)
             sample_weights = tf.gather(class_weight_tensor, class_indices); sample_weights = tf.reshape(sample_weights, (-1, 1))
             focal_loss_per_entry = sample_weights * focal_loss_per_entry
        loss = tf.reduce_sum(focal_loss_per_entry, axis=-1); return loss
    def get_config(self) -> dict:
        config = super().get_config(); config.update(
            gamma=self.gamma, alpha=self.alpha, class_weight=self.class_weight,
            from_logits=self.from_logits, label_smoothing=self.label_smoothing,); return config

# ==============================================================================
# SIMPLE CNN MODEL CREATION 
# ==============================================================================
def create_simple_cnn_model(input_shape: Tuple[int, int], num_classes: int,
                            model_config: Dict[str, Any],
                            optimizer_config: Dict[str, Any]
                            ) -> Model:
    """ Creates a compiled simple sequential CNN model. """

    conv_filters_list = model_config.get('conv_filters', [32, 64, 128])
    kernel_size = model_config.get('conv_kernel_size', 7)
    use_global_avg_pool = model_config.get('use_global_avg_pool', True)
    head_dense_units = model_config.get('head_dense_units', 64)
    dropout_rate = model_config.get('dropout_rate', 0.5)
    inputs = Input(shape=input_shape, name="spectral_input")
    x = inputs
    for i, filters in enumerate(conv_filters_list):
        block_num = i + 1
        x = Conv1D(filters=filters, kernel_size=kernel_size, padding='same',
                   kernel_initializer='he_normal', name=f"conv{block_num}")(x)
        x = BatchNormalization(name=f"bn{block_num}")(x)
        x = Activation('relu', name=f"relu{block_num}")(x)
        x = MaxPooling1D(pool_size=2, strides=2, name=f"pool{block_num}")(x)
    if use_global_avg_pool:
        x = GlobalAveragePooling1D(name="global_avg_pool")(x)
    else:
        x = Flatten(name="flatten")(x)
    x = Dropout(dropout_rate, name="head_dropout_1")(x)
    x = Dense(head_dense_units, activation='relu', kernel_initializer='he_normal', name="head_dense")(x)
    x = Dropout(dropout_rate, name="head_dropout_2")(x)
    outputs = Dense(num_classes, activation='softmax', name="output_probs")(x)
    model = Model(inputs=inputs, outputs=outputs, name="Simple_1D_CNN_KFold_PaperStrategy") # *** Updated name ***
    optimizer = tf.keras.optimizers.Adam(
        learning_rate=optimizer_config.get('learning_rate', 1e-4),
        clipnorm=optimizer_config.get('clipnorm', 1.0)
    )
    loss_fn = CategoricalFocalLoss(gamma=model_config.get('focal_loss_gamma', 2.0))
    model.compile(optimizer=optimizer, loss=loss_fn, metrics=['accuracy'])
    return model

# ==============================================================================
# DATA LOADING AND SPLITTING FUNCTIONS 
# ==============================================================================
def load_data(main_data_path: str) -> Tuple[pd.DataFrame, pd.Series, np.ndarray, pd.DataFrame]:
    """ Loads and prepares Raman data, returning X, y, sample_ids, and the wide DataFrame."""
    print(f"[INFO] Loading data from: {main_data_path}")
    class_folders = os.listdir(main_data_path)
    class_folders_dict = {folder: os.listdir(os.path.join(main_data_path, folder))
                          for folder in class_folders if not folder.startswith('.')}
    data_frames = []
    def load_file(file_path, label, sample_number):
        i = file_path.split('/'); yes = i[-1]; spectral_no = 0; o = yes.split('_')
        try:
            parts = yes.replace('.csv', '').split('_')
            numeric_parts = [p for p in parts if p.isdigit()]
            spectral_no = numeric_parts[-1] if numeric_parts else '0'
        except Exception: spectral_no = 'unknown'
        try:
            df = pd.read_csv(file_path, delimiter=',', skiprows=22, on_bad_lines='skip')
            if 'xaxis' not in df.columns or 'raman' not in df.columns: return None
            df['label'] = label; df['sample_number'] = sample_number + " - " + str(spectral_no); return df
        except Exception as e: print(f"[WARNING] Error reading {file_path}: {e}"); return None
    def aggregate_sample_folder(sample_folder_path, label, sample_number, data_frames):
        if not os.path.isdir(sample_folder_path): return
        for file_name in os.listdir(sample_folder_path):
            if file_name.endswith('.csv') and not file_name.startswith('.'):
                file_path = os.path.join(sample_folder_path, file_name); df = load_file(file_path, label, sample_number)
                if df is not None: data_frames.append(df)
    for class_name in class_folders_dict:
        if class_name.startswith('.'): continue
        class_path = os.path.join(main_data_path, class_name);
        if not os.path.isdir(class_path): continue
        for sample_folder_name in class_folders_dict[class_name]:
            sample_folder_path = os.path.join(class_path, sample_folder_name)
            if os.path.isdir(sample_folder_path):
                aggregate_sample_folder(sample_folder_path, class_name, sample_folder_name, data_frames)
    if not data_frames: raise ValueError("No valid data loaded.")
    all_data = pd.concat(data_frames, ignore_index=True)
    all_data['label_sample'] = all_data['label'] + ' ' + all_data['sample_number']
    all_data['sample_id'] = all_data['label_sample'].apply(lambda x: x.split(' - ')[0] if isinstance(x, str) and ' - ' in x else 'unknown_sample')
    sample_id_map = all_data[['label_sample', 'sample_id']].drop_duplicates().set_index('label_sample')['sample_id']
    if 'sample_number' in all_data.columns: all_data.drop('sample_number', axis=1, inplace=True)
    if 'baseline' in all_data.columns: all_data.drop('baseline', axis=1, inplace=True)
    pivot_index_cols = ['label_sample', 'label', 'xaxis']
    if not all(col in all_data.columns for col in pivot_index_cols): raise ValueError(f"Cannot pivot: Missing columns. Have: {all_data.columns.tolist()}")
    all_data_unique = all_data.drop_duplicates(subset=pivot_index_cols)
    reshaped_data_df = all_data_unique.set_index(pivot_index_cols)['raman'].unstack(); reshaped_data_df.reset_index(inplace=True)
    reshaped_data_df['sample_id'] = reshaped_data_df['label_sample'].map(sample_id_map); reshaped_data_df['sample_id'].fillna('unknown_sample', inplace=True)
    reshaped_data_df = reshaped_data_df.drop('label_sample', axis=1)
    feature_cols = [col for col in reshaped_data_df.columns if col not in ['label', 'sample_id']]
    reshaped_data_df[feature_cols] = reshaped_data_df[feature_cols].fillna(0)
    X = reshaped_data_df[feature_cols]; y = reshaped_data_df['label']
    sample_ids = reshaped_data_df['sample_id'].values
    print(f"[INFO] Data loading complete. Features: {X.shape}, Labels: {y.shape}, Samples: {len(np.unique(sample_ids))}")
    return X, y, sample_ids, reshaped_data_df


def stratified_fixed_samples_per_class_split_train_test(
    X: pd.DataFrame, y: pd.Series, sample_ids: np.ndarray,
    test_samples_per_class: int,
    train_samples_per_class: int,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """ Performs the initial stratified split based on samples. """
    y_series = y if isinstance(y, pd.Series) else pd.Series(y, index=X.index)
    sample_df = pd.DataFrame({'sample_id': sample_ids, 'label': y_series}).drop_duplicates()
    class_names = np.unique(y_series); n_classes = len(class_names)

    required_samples_per_class = test_samples_per_class + train_samples_per_class
    print(f"[INFO] Attempting initial stratified split: {test_samples_per_class} test, {train_samples_per_class} train sample(s)/class.")
    print(f"[INFO] Requires at least {required_samples_per_class} unique samples per class.")

    train_samples_list = []; test_samples_list = []
    np.random.seed(random_state)

    for class_name in class_names:
        class_samples = sample_df[sample_df['label'] == class_name]['sample_id'].unique()
        n_class_samples = len(class_samples)
        if n_class_samples < required_samples_per_class:
            raise ValueError(f"Class '{class_name}' has only {n_class_samples} unique samples, but {required_samples_per_class} are required for the initial train/test split.")

        shuffled_class_samples = np.random.permutation(class_samples)
        class_test_samples = shuffled_class_samples[:test_samples_per_class]
        class_train_samples = shuffled_class_samples[test_samples_per_class : required_samples_per_class]

        test_samples_list.extend(class_test_samples)
        train_samples_list.extend(class_train_samples)

    train_mask = np.isin(sample_ids, train_samples_list)
    test_mask = np.isin(sample_ids, test_samples_list)

    X_train_outer = X.loc[train_mask]; X_test_outer = X.loc[test_mask]
    y_train_outer = y_series.loc[train_mask]; y_test_outer = y_series.loc[test_mask]

    total_test_samples_sel = len(test_samples_list); total_train_samples_sel = len(train_samples_list)
    print(f"\n[INFO] Initial Stratified Split Result:")
    print(f"  Unique Train Samples Selected (for k-fold): {total_train_samples_sel} (~{train_samples_per_class}/class)")
    print(f"  Unique Test Samples Selected (final eval): {total_test_samples_sel} (~{test_samples_per_class}/class)")
    print(f"  Resulting Train Spectra (for k-fold): {len(X_train_outer)}")
    print(f"  Resulting Test Spectra (final eval): {len(X_test_outer)}")

    if set(train_samples_list).intersection(set(test_samples_list)):
        print("[ERROR] Overlap detected between initial TRAIN and TEST sample sets!")

    return X_train_outer, X_test_outer, y_train_outer, y_test_outer

# ==============================================================================
# PLOTTING AND METRIC FUNCTIONS 
# ==============================================================================
def generate_per_class_accuracy_plot(path_for_saving: str, all_results: List[Dict[str, Any]],
                                     class_names: np.ndarray, model_type: str = "CNN") -> Optional[str]:
    print(f"[INFO] Generating per-class sensitivity plot for {model_type}...")
    viz_path = os.path.join(path_for_saving, "visualizations")
    os.makedirs(viz_path, exist_ok=True)
    class_sensitivities = defaultdict(list)
    for res in all_results:
        if 'test_sensitivities' in res and isinstance(res['test_sensitivities'], list) and len(res['test_sensitivities']) == len(class_names):
            for i, name in enumerate(class_names):
                 sens_val = res['test_sensitivities'][i]
                 if sens_val is not None and not np.isnan(sens_val):
                     class_sensitivities[name].append(sens_val)
        else: print(f"[WARNING] Missing/mismatched test_sensitivities in iter {res.get('iteration', 'N/A')}")
    means, stds, valid_names = [], [], []
    for name in class_names:
        if name in class_sensitivities and class_sensitivities[name]:
            means.append(np.mean(class_sensitivities[name])); stds.append(np.std(class_sensitivities[name])); valid_names.append(name)
        else: means.append(0.0); stds.append(0.0); valid_names.append(name); print(f"[WARNING] No sensitivity data for class: {name}")
    if not valid_names: print("[ERROR] No valid data to plot per-class sensitivity."); return None
    fig, ax = plt.subplots(figsize=(10, max(6, len(valid_names)*0.5))); sorted_indices = np.argsort(means)
    sorted_names=[valid_names[i] for i in sorted_indices]; sorted_means=[means[i] for i in sorted_indices]; sorted_stds=[stds[i] for i in sorted_indices]
    y_pos = np.arange(len(sorted_names))
    ax.barh(y_pos, sorted_means, xerr=sorted_stds, align='center', color='#4682B4', ecolor='black', capsize=5)
    ax.set_yticks(y_pos); ax.set_yticklabels(sorted_names); ax.invert_yaxis()
    ax.set_xlabel('Mean Sensitivity (Recall)'); ax.set_ylabel('Tissue Type')
    ax.set_title(f'Per-Class Performance (Mean Sensitivity) - {model_type} (Stratified Split)')
    ax.set_xlim(0, 1.05); ax.grid(axis='x', linestyle='--', alpha=0.6)
    plt.figtext(0.5, 0.01, 'Error bars represent ±1 Standard Deviation across iterations', ha='center', fontsize=8)
    plt.tight_layout(rect=[0, 0.03, 1, 0.97])
    viz_file = os.path.join(viz_path, f'per_class_sensitivity_{model_type.lower().replace(" ","_")}_kfold_paper.png') # *** Updated hint ***
    try:
        plt.savefig(viz_file, dpi=300); plt.close(fig); print(f"[INFO] Plot saved to {viz_file}")
    except Exception as e: print(f"[ERROR] Failed to save sensitivity plot: {e}"); plt.close(fig); return None
    try:
        accuracy_table = {'Tissue Type': class_names,
                          'Mean Sensitivity (Per-Class Accuracy/Recall)': [f"{np.mean(class_sensitivities.get(name, [np.nan])):.4f}" for name in class_names], # *** Updated label ***
                          'Std Dev': [f"{np.std(class_sensitivities.get(name, [np.nan])):.4f}" for name in class_names]}
        table_file = os.path.join(viz_path, f'per_class_sensitivity_{model_type.lower().replace(" ","_")}_kfold_paper.csv') # *** Updated hint ***
        pd.DataFrame(accuracy_table).to_csv(table_file, index=False); print(f"[INFO] Data table saved to {table_file}")
    except Exception as e: print(f"[ERROR] Failed to save sensitivity data table: {e}")
    return viz_file

def generate_confusion_matrix_heatmap(path_for_saving: str, avg_conf_mat: Optional[np.ndarray],
                                       class_names: np.ndarray, model_type: str = "CNN") -> Optional[str]:
    print(f"[INFO] Generating average confusion matrix heatmap for {model_type}...")
    viz_path = os.path.join(path_for_saving, "visualizations"); os.makedirs(viz_path, exist_ok=True)
    if avg_conf_mat is None or avg_conf_mat.shape != (len(class_names), len(class_names)):
        print("[ERROR] Skipping Confusion Matrix heatmap: Invalid or missing matrix."); return None
    fig, ax = plt.subplots(figsize=(10, 8)); row_sums = avg_conf_mat.sum(axis=1, keepdims=True)
    cm_normalized = np.divide(avg_conf_mat, row_sums, out=np.zeros_like(avg_conf_mat, dtype=float), where=row_sums!=0)
    #sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Blues', xticklabels=class_names, yticklabels=class_names, ax=ax) # Consider fmt='.3f'
    sns.heatmap(cm_normalized, annot=True, fmt='.1%', cmap='Blues', xticklabels=class_names, yticklabels=class_names, ax=ax)
    
    ax.set_title(f'Normalized Average Confusion Matrix ({model_type} - Sensitivity/Recall per True Class)')
    ax.set_ylabel('True Label'); ax.set_xlabel('Predicted Label')
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    plt.setp(ax.get_yticklabels(), rotation=0); plt.tight_layout()
    cm_file = os.path.join(viz_path, f'confusion_matrix_heatmap_{model_type.lower().replace(" ","_")}_kfold_paper.png') # *** Updated hint ***
    try:
        plt.savefig(cm_file, dpi=300); plt.close(fig); print(f"[INFO] Heatmap saved to {cm_file}")
    except Exception as e: print(f"[ERROR] Failed to save confusion matrix heatmap: {e}"); plt.close(fig); return None
    return cm_file

# ==============================================================================
# *** MODIFIED PIPELINE FUNCTION (K-Fold determines final epochs) ***
# ==============================================================================
def run_cnn_pipeline_kfold_determines_epochs(
        X: pd.DataFrame, y: pd.Series, sample_ids: np.ndarray, encoder: OneHotEncoder,
        config: Dict[str, Any],
        iteration_num: int
    ) -> Optional[Dict[str, Any]]:
    """
    Runs a single iteration based on the paper's strategy:
    1. Initial Train(for kfold)/Test split (e.g., 5/1 samples).
    2. K-fold CV on the Train set:
        - Train each fold with EarlyStopping on VALIDATION loss.
        - Record the epoch number where validation loss was minimized for each fold.
    3. Calculate the average "best epoch" from K-fold CV.
    4. Train final model on the full Train set for this calculated number of epochs.
    5. Evaluate final model on the Test set.
    """
    # --- Get relevant config values ---
    split_config = config['data_split']
    train_config = config['training']
    model_arch_config = config['model_architecture']
    optimizer_config = config['optimizer']
    paths_config = config['paths']
    filenames_config = config['filenames']
    k_folds = train_config.get('k_folds', 5)
    # *** Epochs for K-Fold (Needs to be potentially long enough to find minimum) ***
    max_epochs_per_fold = train_config.get('max_epochs_per_fold', 250) # Max epochs for *each fold* during CV
    kfold_patience = train_config.get('kfold_early_stopping_patience', 25) # Patience for *each fold* during CV

    iteration_path = os.path.join(paths_config['results_base'], f"iteration_{iteration_num:02d}")
    os.makedirs(iteration_path, exist_ok=True)
    print(f"\n--- ITERATION {iteration_num}/{config['evaluation']['n_iterations']} --- Path: {iteration_path}")

    y_np = y.to_numpy() if isinstance(y, pd.Series) else np.array(y)
    class_names = np.unique(y_np)
    n_classes = len(class_names)
    class_to_int = {name: i for i, name in enumerate(class_names)}

    # STEP 1: Initial Split
    print("\n[STEP 1] Performing Initial Stratified Train/Test Split...")
    try:
        X_train_outer_pd, X_test_outer_pd, y_train_outer_pd, y_test_outer_pd = \
            stratified_fixed_samples_per_class_split_train_test(
                X, y, sample_ids,
                test_samples_per_class=split_config['test_samples_per_class'],
                train_samples_per_class=split_config['train_samples_per_class'],
                random_state=iteration_num * config.get('random_seed_base', 42)
            )
    except ValueError as e:
        print(f"[ERROR] Iteration {iteration_num} failed during initial splitting: {e}")
        return None

    # STEP 2: Preprocessing
    print("\n[STEP 2] Preprocessing Outer Train/Test Data...")
    scaler = StandardScaler()
    X_train_outer = scaler.fit_transform(X_train_outer_pd)
    X_test_outer = scaler.transform(X_test_outer_pd)
    print("  Outer features scaled.")
    y_train_outer_enc = encoder.transform(y_train_outer_pd.values.reshape(-1, 1))
    y_test_outer_enc = encoder.transform(y_test_outer_pd.values.reshape(-1, 1))
    y_train_outer_int = np.array([class_to_int[label] for label in y_train_outer_pd])
    print("  Outer labels encoded.")
    X_train_outer_r = np.expand_dims(X_train_outer, axis=2)
    X_test_outer_r = np.expand_dims(X_test_outer, axis=2)
    print(f"  Outer data reshaped. Train (for k-fold): {X_train_outer_r.shape}, Test (final): {X_test_outer_r.shape}")

    scaler_save_path = os.path.join(iteration_path, filenames_config['scaler'])
    try:
        joblib.dump(scaler, scaler_save_path)
        print(f"  Scaler for iteration {iteration_num} saved to {scaler_save_path}")
    except Exception as e:
        print(f"[ERROR] Failed to save scaler for iteration {iteration_num}: {e}")

    # --------------------------------------
    # STEP 3: K-Fold CV to Determine Optimal Epochs
    # --------------------------------------
    print(f"\n[STEP 3] Performing {k_folds}-Fold CV to find optimal epochs (Max {max_epochs_per_fold} epochs/fold, Patience={kfold_patience} on Val Loss)...")
    skf = StratifiedKFold(n_splits=k_folds, shuffle=True, random_state=iteration_num * 10 + 42)
    fold_val_accuracies = []
    fold_val_losses = []
    best_val_loss_epochs = [] # *** Store best epoch per fold ***
    fold_num = 0

    for fold_train_idx, fold_val_idx in skf.split(X_train_outer_r, y_train_outer_int):
        fold_num += 1
        print(f"--- Fold {fold_num}/{k_folds} ---")
        X_fold_train, X_fold_val = X_train_outer_r[fold_train_idx], X_train_outer_r[fold_val_idx]
        y_fold_train_enc, y_fold_val_enc = y_train_outer_enc[fold_train_idx], y_train_outer_enc[fold_val_idx]

        fold_model = create_simple_cnn_model(
            input_shape=(X_fold_train.shape[1], X_fold_train.shape[2]),
            num_classes=n_classes, model_config=model_arch_config, optimizer_config=optimizer_config
        )

        # *** Early stopping based on VALIDATION loss for this fold ***
        fold_early_stopping = EarlyStopping(
            monitor='val_loss', # *** MONITORING VALIDATION LOSS ***
            patience=kfold_patience,
            mode='min',
            verbose=1,
            restore_best_weights=True # *** IMPORTANT: restores weights from best val_loss epoch ***
        )

        history_fold = fold_model.fit(
            X_fold_train, y_fold_train_enc,
            epochs=max_epochs_per_fold, # Use as max epochs
            batch_size=train_config.get('batch_size', 32),
            validation_data=(X_fold_val, y_fold_val_enc), # *** NEED VALIDATION DATA ***
            callbacks=[fold_early_stopping], # *** Use fold-specific callback ***
            verbose=0 # Set to 1 or 2 to see fold progress
        )

        # *** Find the epoch with the best validation loss for this fold ***
        # Because restore_best_weights=True, the model is already in its best state.
        # The stopped_epoch attribute tells us when it stopped, but we need the *best* epoch.
        # We find this from the history.
        best_epoch_this_fold_idx = np.argmin(history_fold.history['val_loss'])
        best_epoch_this_fold = best_epoch_this_fold_idx + 1 # Epochs are 1-based
        best_val_loss_epochs.append(best_epoch_this_fold)
        print(f"  Fold {fold_num}: Best validation loss at epoch {best_epoch_this_fold}")

        # Evaluate on validation set (using the restored best weights)
        val_loss, val_accuracy = fold_model.evaluate(X_fold_val, y_fold_val_enc, verbose=0)
        fold_val_accuracies.append(val_accuracy)
        fold_val_losses.append(val_loss)

        del fold_model; tf.keras.backend.clear_session(); gc.collect()

    avg_kfold_val_accuracy = np.mean(fold_val_accuracies) if fold_val_accuracies else np.nan
    avg_kfold_val_loss = np.mean(fold_val_losses) if fold_val_losses else np.nan
    print(f"\n  Avg K-Fold Validation Accuracy: {avg_kfold_val_accuracy:.4f}")
    print(f"  Avg K-Fold Validation Loss:   {avg_kfold_val_loss:.4f}")

    # *** Calculate optimal epochs based on CV ***
    if not best_val_loss_epochs:
        print("[ERROR] No best epochs recorded from K-Fold CV. Cannot determine optimal epochs. Falling back to default.")
        # Fallback: maybe use a default or the max_epochs_per_fold? Let's use a reasonable default.
        optimal_epochs_from_cv = train_config.get('fallback_epochs', 100)
    else:
        # Using mean, rounding up. Median could also be used: np.median(best_val_loss_epochs)
        optimal_epochs_from_cv = math.ceil(np.mean(best_val_loss_epochs))
    print(f"  Determined Optimal Epochs from CV (mean of best val_loss epochs): {optimal_epochs_from_cv}")

    # --------------------------------------
    # STEP 4: Train Final Model for Determined Number of Epochs
    # --------------------------------------
    print(f"\n[STEP 4] Training Final Model on Full Outer Train Set for {optimal_epochs_from_cv} epochs...")

    final_model = create_simple_cnn_model(
        input_shape=(X_train_outer_r.shape[1], X_train_outer_r.shape[2]),
        num_classes=n_classes, model_config=model_arch_config, optimizer_config=optimizer_config
    )

    # *** Train for the fixed number of epochs determined by CV ***
    # *** NO EarlyStopping or restore_best_weights needed here based on this strategy ***
    history_final = final_model.fit(
        X_train_outer_r, y_train_outer_enc,
        epochs=optimal_epochs_from_cv, # *** Use calculated optimal epochs ***
        batch_size=train_config.get('batch_size', 32),
        verbose=2, # Show progress per epoch
        callbacks=None # *** NO callbacks for early stopping ***
    )
    final_epochs_run = len(history_final.history['loss']) # Will be equal to optimal_epochs_from_cv
    print(f"[INFO] Final model training completed after {final_epochs_run} epochs (determined by CV).")

    # *** Save the final model after training is complete ***
    final_model_save_path = os.path.join(iteration_path, filenames_config['final_model'])
    try:
        final_model.save(final_model_save_path)
        print(f"  Final model saved to {final_model_save_path}")
    except Exception as e:
        print(f"[ERROR] Failed to save final model for iteration {iteration_num}: {e}")


    # STEP 5: Evaluate Final Model
    print("\n[STEP 5] Evaluating Final Model on Outer Test Set...")
    # final_model variable holds the state after optimal_epochs_from_cv epochs
    test_loss, test_accuracy = final_model.evaluate(X_test_outer_r, y_test_outer_enc, verbose=0)
    print(f"  Test Loss: {test_loss:.4f}, Test Accuracy: {test_accuracy:.4f}")
    y_pred_proba = final_model.predict(X_test_outer_r); y_pred_indices = np.argmax(y_pred_proba, axis=1)
    y_pred_labels = class_names[y_pred_indices]; y_true_labels = y_test_outer_pd.astype(str).values

    # STEP 6: Calculate & Store Metrics
    print("\n[STEP 6] Calculating Performance Metrics...")
    report_str = classification_report(
        y_true_labels, y_pred_labels, labels=class_names, target_names=class_names, zero_division=0)
    conf_mat = confusion_matrix(y_true_labels, y_pred_labels, labels=class_names)
    test_sensitivities, test_specificities = [], []; mean_test_sensitivity=np.nan; mean_test_specificity=np.nan
    try:
        for c_idx in range(n_classes):
            TP=conf_mat[c_idx,c_idx]; FN=np.sum(conf_mat[c_idx,:])-TP; FP=np.sum(conf_mat[:,c_idx])-TP; TN=np.sum(conf_mat)-(TP+FN+FP)
            sens = TP/(TP+FN) if (TP+FN)>0 else 0.0; spec = TN/(TN+FP) if (TN+FP)>0 else 0.0
            test_sensitivities.append(sens); test_specificities.append(spec)
        mean_test_sensitivity=np.mean(test_sensitivities); mean_test_specificity=np.mean(test_specificities)
        print(f"\n  Mean Test Sensitivity (Recall): {mean_test_sensitivity:.4f}"); print(f"  Mean Test Specificity: {mean_test_specificity:.4f}")
    except Exception as e: print(f"[ERROR] Calculating sensitivity/specificity failed: {e}")

    # *** Get info about the final epoch of the final retrain step ***
    final_retrain_loss = history_final.history['loss'][-1]
    final_retrain_accuracy = history_final.history['accuracy'][-1]

    iteration_result = {
        'iteration': iteration_num,
        'kfold_avg_val_accuracy': float(avg_kfold_val_accuracy) if not np.isnan(avg_kfold_val_accuracy) else None,
        'kfold_avg_val_loss': float(avg_kfold_val_loss) if not np.isnan(avg_kfold_val_loss) else None,
        'k_folds': k_folds,
        'cv_determined_epochs': int(optimal_epochs_from_cv), # *** Store the calculated epochs ***
        'cv_best_epoch_per_fold': [int(e) for e in best_val_loss_epochs], # *** Store individual best epochs ***
        # Final Model Info (Trained for fixed epochs)
        'final_train_epochs_run': int(final_epochs_run),
        'final_train_loss_at_end': float(final_retrain_loss),
        'final_train_accuracy_at_end': float(final_retrain_accuracy),
        # Final Model Test Results
        'test_accuracy': float(test_accuracy), 'test_loss': float(test_loss),
        'mean_test_sensitivity': float(mean_test_sensitivity) if not np.isnan(mean_test_sensitivity) else None,
        'mean_test_specificity': float(mean_test_specificity) if not np.isnan(mean_test_specificity) else None,
        'test_sensitivities': [float(s) for s in test_sensitivities],
        'test_specificities': [float(s) for s in test_specificities],
        'test_confusion_matrix': conf_mat.tolist(),
        'test_classification_report': report_str,
    }
    results_file = os.path.join(iteration_path, filenames_config['iteration_results'])
    try:
        with open(results_file, 'w') as f: json.dump(iteration_result, f, indent=4, cls=NpEncoder)
        print(f"[INFO] Iteration {iteration_num} results saved to {results_file}")
    except Exception as e: print(f"[ERROR] Failed to serialize results for iter {iteration_num}: {e}")

    # STEP 7: Save Training History Plot (For Final Retrain Step)
    print("\n[STEP 7] Saving Training History Plot (for final retrain step)...")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    try:
        # Plot the final training history (no early stopping marker needed)
        axes[0].plot(history_final.history['accuracy'], label='Final Train Accuracy')
        axes[0].set_title(f'Iter {iteration_num}: Final Model Training Accuracy ({optimal_epochs_from_cv} epochs)')
        axes[0].set_ylabel('Accuracy'); axes[0].set_xlabel('Epoch'); axes[0].legend(); axes[0].grid(True)

        axes[1].plot(history_final.history['loss'], label='Final Train Loss')
        axes[1].set_title(f'Iter {iteration_num}: Final Model Training Loss ({optimal_epochs_from_cv} epochs)')
        axes[1].set_ylabel('Loss'); axes[1].set_xlabel('Epoch'); axes[1].legend(); axes[1].grid(True)

        plt.tight_layout()
        history_plot_path = os.path.join(iteration_path, filenames_config['history_plot'])
        plt.savefig(history_plot_path, dpi=300); print(f"  Plot saved to {history_plot_path}")
    except Exception as e: print(f"[ERROR] Failed to generate/save final history plot: {e}")
    finally: plt.close(fig)

    del final_model
    tf.keras.backend.clear_session()
    gc.collect()
    return iteration_result

# ==============================================================================
# UTILITY FUNCTIONS
# ==============================================================================
def check_samples_per_class(y: pd.Series, sample_ids: np.ndarray, required_per_class: int) -> bool:

    print("\n--- Checking Sample Availability ---")
    y_series = y if isinstance(y, pd.Series) else pd.Series(y)
    sample_df = pd.DataFrame({'sample_id': sample_ids, 'label': y_series}).drop_duplicates()
    class_counts = sample_df['label'].value_counts()
    print("[INFO] Unique samples per class:")
    all_sufficient = True
    required_classes = set(np.unique(y_series))
    found_classes = set(class_counts.index)
    missing_classes = required_classes - found_classes
    if missing_classes:
        print(f"[ERROR] The following classes present in labels are MISSING from the unique sample list: {missing_classes}")
        all_sufficient = False
    for class_name, count in class_counts.items():
        print(f"  Class '{class_name}': {count} unique samples")
        if count < required_per_class:
            print(f"    [ERROR] Insufficient samples! Need {required_per_class}.")
            all_sufficient = False
    if not all_sufficient:
         print(f"\n[FATAL ERROR] Not all classes have enough unique samples ({required_per_class} needed) for the requested initial Train/Test split, OR some classes were missing.")
         return False
    print("[INFO] All classes have sufficient unique samples for the initial split.")
    return True


class NpEncoder(json.JSONEncoder):

    def default(self, obj):
        if isinstance(obj, np.integer): return int(obj)
        elif isinstance(obj, np.floating):
            if np.isnan(obj): return None
            if np.isinf(obj): return None
            return float(obj)
        elif isinstance(obj, np.ndarray): return obj.tolist()
        elif pd.isna(obj): return None
        else: return super(NpEncoder, self).default(obj)

# ==============================================================================
# FEATURE IMPORTANCE FUNCTION 
# ==============================================================================
def compute_feature_importance(model, input_data):
    if not isinstance(input_data, tf.Tensor):
        input_data = tf.convert_to_tensor(input_data, dtype=tf.float32)
    with tf.GradientTape() as tape:
        tape.watch(input_data)
        predictions = model(input_data, training=False)
    gradients = tape.gradient(predictions, input_data)
    if gradients is None:
        print("[ERROR] Gradients are None. Check model structure or input data.")
        return np.zeros_like(input_data.numpy())
    importance_map = tf.abs(gradients).numpy()
    return importance_map

# ==============================================================================
# MAIN EXECUTION BLOCK (*** K-Fold determines epochs + Feat Importance ***)
# ==============================================================================
if __name__ == "__main__":
    script_start_time = time.time()

    # --- Central Configuration ---
    CONFIG: Dict[str, Any] = {
        "paths": {
            "data": "", # *** CHANGE THIS ***
            "results_base": "", # *** CHANGE THIS & Name ***
        },
        "data_split": {
            "test_samples_per_class": 1,
            "train_samples_per_class": 5, # For k-fold CV & final train
        },
        "training": {
            "k_folds": 5,
            
            "max_epochs_per_fold": 250, # How long each fold *can* run during CV
            "kfold_early_stopping_patience": 25, # Patience on val_loss during CV
            "fallback_epochs": 100, # Used if CV fails to determine optimal epochs
            "batch_size": 32,
           
        },
        "model_architecture": {
            "model_type": "SimpleCNN_KFold_PaperStrategy_FeatImpBest",
            "conv_filters": [32, 64, 128],
            "conv_kernel_size": 7,
            "use_global_avg_pool": True,
            "head_dense_units": 64,
            "dropout_rate": 0.5,
            "focal_loss_gamma": 2.0,
        },
        "optimizer": {
            "learning_rate": 1e-4,
            "clipnorm": 1.0,
        },
        "evaluation": {
            "n_iterations": 30, # Reduced for quicker testing, increase later
        },
        "filenames": {
             "final_model": "final_model_kfold_epochs.keras", 
             "scaler": "scaler_iter.joblib",
             "iteration_results": "iteration_results_kfold_paper.json", 
             "history_plot": "final_train_history_kfold_paper.png", 
             "final_summary": "final_summary_results_kfold_paper.json", 
             "sensitivity_plot": "final_sensitivity_plot_kfold_paper.png", 
             "sensitivity_data": "final_sensitivity_data_kfold_paper.csv", 
             "cm_plot": "final_confusion_matrix_kfold_paper.png",
             "featimp_overall_plot": "overall_importance_wavenumbers.png",
             "featimp_tissue_plot_prefix": "tissue_importance_wavenumbers",
             "featimp_overall_csv": "overall_feature_importances.csv",
             "featimp_tissue_csv_prefix": "tissue_feature_importances",
             "featimp_all_tissues_plot": "all_tissue_importance_wavenumbers.png",
        },
        "random_seed_base": 42,
        "notes": "Simple CNN. Outer loop: 5(Tr-KFold)/1(Te) sample split. Inner: 5-Fold CV determines optimal epochs based on minimum val_loss per fold (patience=25). Final model trained on full train set for avg optimal epochs. Eval on 1Te set. Feature Importance calculated on BEST iteration model.",
    }
    # --- End Configuration ---

    print("=" * 70)
    print(f"{CONFIG['model_architecture']['model_type']} PIPELINE")
    print(f"Mode: {CONFIG['notes']}")
    print("=" * 70)
    print("\nConfiguration:")
    print(json.dumps(CONFIG, indent=2, cls=NpEncoder)); print("-" * 70)

    RESULTS_BASE_PATH = CONFIG['paths']['results_base']
    os.makedirs(RESULTS_BASE_PATH, exist_ok=True)
    VIS_PATH = os.path.join(RESULTS_BASE_PATH, "visualizations")
    os.makedirs(VIS_PATH, exist_ok=True)

    print("\n--- Loading and Preparing Data ---")
    try:
        X_data, y_data, sample_ids_data, reshaped_data_df = load_data(CONFIG['paths']['data'])
        n_classes_data = len(np.unique(y_data))
        class_names_global = np.unique(y_data)
        print(f"[INFO] Dataset contains {n_classes_data} classes.")
    except Exception as e: print(f"\n[FATAL ERROR] during data loading: {e}"); traceback.print_exc(); exit(1)

    required_samples = (CONFIG['data_split']['test_samples_per_class'] +
                        CONFIG['data_split']['train_samples_per_class'])
    if not check_samples_per_class(y_data, sample_ids_data, required_samples): exit(1)

    global_encoder = OneHotEncoder(sparse_output=False, categories=[class_names_global] * 1, handle_unknown='error')
    global_encoder.fit(y_data.values.reshape(-1, 1))
    print("[INFO] Global OneHotEncoder fitted.")

    print("\n--- Starting Pipeline Iterations ---")
    all_iteration_results = []
    num_iterations = CONFIG['evaluation']['n_iterations']
    global_start_time = time.time()

    for i in range(1, num_iterations + 1):
        iter_start_time = time.time()
        iteration_result = run_cnn_pipeline_kfold_determines_epochs(
            X=X_data, y=y_data, sample_ids=sample_ids_data,
            encoder=global_encoder,
            config=CONFIG, iteration_num=i
        )
        iter_end_time = time.time()
        if iteration_result:
            all_iteration_results.append(iteration_result)
            test_acc = iteration_result.get('test_accuracy', np.nan)
            kfold_acc = iteration_result.get('kfold_avg_val_accuracy', np.nan)
            # *** Report the determined epochs ***
            epochs_det = iteration_result.get('cv_determined_epochs', 'N/A')
            print(f"[INFO] Iteration {i} completed in {iter_end_time - iter_start_time:.2f} seconds. Avg K-Fold Acc: {kfold_acc:.4f}, Final Test Acc: {test_acc:.4f}. Final Train Epochs: {epochs_det}")
        else:
            print(f"[WARNING] Iteration {i} failed or was skipped. Duration: {iter_end_time - iter_start_time:.2f} seconds.")

    # --- Final Aggregation and Reporting ---
    print("\n" + "="*30 + " FINAL AGGREGATED RESULTS " + "="*30)
    best_iter_num = -1
    if not all_iteration_results:
         print("[ERROR] No iterations completed successfully. Cannot aggregate results.")
         final_summary_data = {"error": "No successful iterations.", "config": CONFIG}
         num_successful_iterations = 0
    else:
        num_successful_iterations = len(all_iteration_results)
        print(f"[INFO] Aggregating results across {num_successful_iterations} successful iterations.")

        # Find Best Iteration (based on test accuracy, then test loss)
        best_accuracy = -1.0; best_loss = float('inf')
        for iter_res in all_iteration_results:
            current_iter = iter_res.get('iteration', -1)
            current_acc = iter_res.get('test_accuracy')
            current_loss = iter_res.get('test_loss')
            if current_acc is not None and not np.isnan(current_acc):
                if current_acc > best_accuracy:
                    best_accuracy = current_acc
                    best_loss = current_loss if (current_loss is not None and not np.isnan(current_loss)) else float('inf')
                    best_iter_num = current_iter
                elif current_acc == best_accuracy:
                    if current_loss is not None and not np.isnan(current_loss) and current_loss < best_loss:
                         best_loss = current_loss
                         best_iter_num = current_iter
        if best_iter_num != -1: print(f"\n[INFO] Best iteration identified: {best_iter_num} (Test Accuracy: {best_accuracy:.4f}, Test Loss: {best_loss:.4f})")
        else: print("[WARNING] Could not determine best iteration. Feature importance may fail or use last available.")
        if best_iter_num == -1 and all_iteration_results: best_iter_num = all_iteration_results[-1].get('iteration', -1)

        # Aggregation Code
        def safe_mean_std(data):
             if not data: return np.nan, np.nan
             data_clean = [x for x in data if x is not None and not np.isnan(x)]
             if not data_clean: return np.nan, np.nan
             return np.mean(data_clean), np.std(data_clean)

        test_accuracies = [res.get('test_accuracy') for res in all_iteration_results]
        test_sens_mean = [res.get('mean_test_sensitivity') for res in all_iteration_results]
        test_spec_mean = [res.get('mean_test_specificity') for res in all_iteration_results]
        kfold_val_accuracies = [res.get('kfold_avg_val_accuracy') for res in all_iteration_results]
        kfold_val_losses = [res.get('kfold_avg_val_loss') for res in all_iteration_results]
        # *** Get the determined epochs from CV ***
        cv_determined_epochs_list = [res.get('cv_determined_epochs') for res in all_iteration_results]
        final_train_losses_end = [res.get('final_train_loss_at_end') for res in all_iteration_results]
        final_train_accuracies_end = [res.get('final_train_accuracy_at_end') for res in all_iteration_results]
        
        
        test_acc_mean, test_acc_std = safe_mean_std(test_accuracies)
        test_sens_mean, test_sens_std = safe_mean_std(test_sens_mean)
        test_spec_mean, test_spec_std = safe_mean_std(test_spec_mean)
        kfold_acc_mean, kfold_acc_std = safe_mean_std(kfold_val_accuracies)
        kfold_loss_mean, kfold_loss_std = safe_mean_std(kfold_val_losses)
        # *** Calculate mean/std for determined epochs ***
        cv_epochs_mean, cv_epochs_std = safe_mean_std(cv_determined_epochs_list)
        final_train_loss_mean, final_train_loss_std = safe_mean_std(final_train_losses_end)
        final_train_acc_mean, final_train_acc_std = safe_mean_std(final_train_accuracies_end)

        print(f"\nOverall Performance Metrics (Mean ± Std Dev over {num_successful_iterations} iterations):")
        print(f"  TEST Accuracy:        {test_acc_mean:.4f} ± {test_acc_std:.4f}")
        print(f"  TEST Mean Sensitivity: {test_sens_mean:.4f} ± {test_sens_std:.4f}")
        print(f"  TEST Mean Specificity: {test_spec_mean:.4f} ± {test_spec_std:.4f}")
        print(f"  Avg K-Fold Val Acc:   {kfold_acc_mean:.4f} ± {kfold_acc_std:.4f}")
        print(f"  Avg K-Fold Val Loss:  {kfold_loss_mean:.4f} ± {kfold_loss_std:.4f}")
        # *** Report the determined epochs info ***
        print(f"  Avg Final Epochs (Determined by CV): {cv_epochs_mean:.1f} ± {cv_epochs_std:.1f}")
        print(f"  Avg Final Train Loss (End Epoch): {final_train_loss_mean:.4f} ± {final_train_loss_std:.4f}")
        print(f"  Avg Final Train Acc (End Epoch):  {final_train_acc_mean:.4f} ± {final_train_acc_std:.4f}")

        # Per-class aggregation
        per_class_results = {name: {'sensitivities': [], 'specificities': []} for name in class_names_global}
        for res in all_iteration_results:
             if 'test_sensitivities' in res and isinstance(res['test_sensitivities'], list) and len(res['test_sensitivities']) == len(class_names_global) and \
                'test_specificities' in res and isinstance(res['test_specificities'], list) and len(res['test_specificities']) == len(class_names_global):
                 for i_cls, name in enumerate(class_names_global):
                     sens_val = res['test_sensitivities'][i_cls]; spec_val = res['test_specificities'][i_cls]
                     if sens_val is not None and not np.isnan(sens_val): per_class_results[name]['sensitivities'].append(sens_val)
                     if spec_val is not None and not np.isnan(spec_val): per_class_results[name]['specificities'].append(spec_val)

        print("\nPer-Class TEST Performance (Mean ± Std Dev):")
        per_class_summary_agg = {}
        for name in class_names_global:
            sens = per_class_results[name]['sensitivities']; spec = per_class_results[name]['specificities']
            mean_s, std_s = safe_mean_std(sens); mean_p, std_p = safe_mean_std(spec)
            print(f"  {name}:\n    Sensitivity (Per-Class Accuracy/Recall): {mean_s:.4f} ± {std_s:.4f}\n    Specificity: {mean_p:.4f} ± {std_p:.4f}")
            per_class_summary_agg[name] = {'sensitivity_mean': mean_s, 'sensitivity_std': std_s, 'specificity_mean': mean_p, 'specificity_std': std_p}

        # Average Confusion Matrix 
        avg_conf_mat = np.zeros((n_classes_data, n_classes_data), dtype=float); valid_matrices = 0
        for res in all_iteration_results:
             if 'test_confusion_matrix' in res and isinstance(res['test_confusion_matrix'], list):
                  cm = np.array(res['test_confusion_matrix']);
                  if cm.shape == (n_classes_data, n_classes_data): avg_conf_mat += cm; valid_matrices += 1
        if valid_matrices > 0: avg_conf_mat /= valid_matrices
        else: avg_conf_mat = None
        if avg_conf_mat is not None: print("\nAverage Confusion Matrix (TEST Set, Rounded):"); print(np.round(avg_conf_mat, 2))
        else: print("\n[WARNING] Could not calculate average confusion matrix.")

        # Generate final plots 
        model_type_str = CONFIG['model_architecture']['model_type']
        generate_confusion_matrix_heatmap(RESULTS_BASE_PATH, avg_conf_mat, class_names_global, model_type=model_type_str)
        generate_per_class_accuracy_plot(RESULTS_BASE_PATH, all_iteration_results, class_names_global, model_type=model_type_str)

        # Prepare final summary dictionary
        final_summary_data = {
            'config': CONFIG,
            'summary_metrics': {
                'num_successful_iterations': num_successful_iterations,
                'test_accuracy_mean': test_acc_mean, 'test_accuracy_std': test_acc_std,
                'test_mean_sensitivity_mean': test_sens_mean, 'test_mean_sensitivity_std': test_sens_std,
                'test_mean_specificity_mean': test_spec_mean, 'test_mean_specificity_std': test_spec_std,
                'kfold_avg_val_accuracy_mean': kfold_acc_mean, 'kfold_avg_val_accuracy_std': kfold_acc_std,
                'kfold_avg_val_loss_mean': kfold_loss_mean, 'kfold_avg_val_loss_std': kfold_loss_std,
                'avg_cv_determined_epochs_mean': cv_epochs_mean,
                'avg_cv_determined_epochs_std': cv_epochs_std,
                'final_train_loss_mean': final_train_loss_mean, 
                'final_train_loss_std': final_train_loss_std,
                'final_train_accuracy_mean': final_train_acc_mean, 
                'final_train_accuracy_std': final_train_acc_std,
                'best_iteration_num': best_iter_num,
                'best_iteration_test_accuracy': best_accuracy if best_iter_num != -1 else None,
            },
            'per_class_test_summary': per_class_summary_agg,
            'average_test_confusion_matrix': avg_conf_mat.tolist() if avg_conf_mat is not None else None,
        }

    # --- Save Final Summary ---
    final_summary_path = os.path.join(RESULTS_BASE_PATH, CONFIG['filenames']['final_summary'])
    try:
        with open(final_summary_path, 'w') as f: json.dump(final_summary_data, f, indent=4, cls=NpEncoder)
        print(f"\n[INFO] Final results summary saved to {final_summary_path}")
    except Exception as e: print(f"[ERROR] Failed to save final summary: {e}")

    # ==============================================================================
    # FEATURE IMPORTANCE CALCULATION (Using BEST Iteration) 
    # ==============================================================================
    print("\n" + "="*30 + " FEATURE IMPORTANCE ANALYSIS (Using Best Iteration) " + "="*30)
    if best_iter_num != -1:
        try:
            best_iter_path = os.path.join(RESULTS_BASE_PATH, f"iteration_{best_iter_num:02d}")
            model_load_path = os.path.join(best_iter_path, CONFIG['filenames']['final_model'])
            scaler_load_path = os.path.join(best_iter_path, CONFIG['filenames']['scaler'])

            print(f"[INFO] Loading final model from BEST iteration ({best_iter_num}) for importance: {model_load_path}")
            custom_objects = {'CategoricalFocalLoss': CategoricalFocalLoss}
            importance_model = load_model(model_load_path, custom_objects=custom_objects)

            print(f"[INFO] Loading scaler from BEST iteration ({best_iter_num}): {scaler_load_path}")
            scaler_for_importance = joblib.load(scaler_load_path)

            print("[INFO] Calculating feature importance per tissue type...")
            feature_importances = {}
            wavenumbers = X_data.columns.astype(float).to_numpy()

            for tissue in class_names_global:
                print(f"  Calculating for tissue: {tissue}")
                subset_df = reshaped_data_df[reshaped_data_df['label'] == tissue]
                if subset_df.empty: continue
                features_subset = subset_df.drop(['label', 'sample_id'], axis=1).values
                features_scaled = scaler_for_importance.transform(features_subset)
                features_reshaped = np.expand_dims(features_scaled, axis=2)
                importance = compute_feature_importance(importance_model, features_reshaped)
                feature_importances[tissue] = np.mean(importance, axis=0)
            print("[INFO] Feature Importance calculation complete.")

            # --- Aggregate and Save Overall Importance ---
            if feature_importances:
                print("[INFO] Aggregating overall feature importance...")
                shapes = {imp.shape for imp in feature_importances.values()}
                if len(shapes) > 1:
                    print(f"[ERROR] Inconsistent importance map shapes found: {shapes}. Cannot calculate overall importance.")
                    overall_importance = None
                else:
                    overall_importance = np.mean(list(feature_importances.values()), axis=0)
                    print(f"  Overall importance shape: {overall_importance.shape}")
                    overall_importance_flat = overall_importance.flatten()
                    if len(wavenumbers) == len(overall_importance_flat):
                        df_overall = pd.DataFrame({'Wavenumber': wavenumbers, 'Importance': overall_importance_flat})
                        overall_csv_path = os.path.join(VIS_PATH, CONFIG['filenames']['featimp_overall_csv'])
                        df_overall.to_csv(overall_csv_path, index=False)
                        print(f"  Overall feature importances saved to {overall_csv_path}")
                        plt.figure(figsize=(14, 6))
                        plt.plot(wavenumbers, overall_importance_flat, color='red', marker='.', linestyle='-', linewidth=1, markersize=4)
                        plt.title(f'Overall Feature Importance Across All Tissues (Best Iteration {best_iter_num} Model)')
                        plt.xlabel('Wavenumber (cm$^{-1}$)')
                        plt.ylabel('Mean Absolute Gradient')
                        plt.grid(True)
                        overall_plot_path = os.path.join(VIS_PATH, CONFIG['filenames']['featimp_overall_plot'])
                        plt.savefig(overall_plot_path, dpi=300)
                        plt.close()
                        print(f"  Overall feature importance plot saved to {overall_plot_path}")
                    else:
                         print(f"[ERROR] Length mismatch between wavenumbers ({len(wavenumbers)}) and overall importance ({len(overall_importance_flat)}). Cannot save/plot overall CSV.")
            else:
                print("[WARNING] No feature importances were calculated. Skipping aggregation and overall plots.")
                overall_importance = None

            # --- Save and Plot Importance per Tissue ---
            print("[INFO] Saving/Plotting feature importance per tissue type...")
            plt.figure(figsize=(14, 8))
            for tissue, importance in feature_importances.items():
                importance_flat = importance.flatten()
                if len(wavenumbers) == len(importance_flat):
                    df_tissue = pd.DataFrame({'Wavenumber': wavenumbers, 'Importance': importance_flat})
                    tissue_csv_filename = f"{CONFIG['filenames']['featimp_tissue_csv_prefix']}_{tissue.replace(' ','_')}.csv"
                    tissue_csv_path = os.path.join(VIS_PATH, tissue_csv_filename)
                    df_tissue.to_csv(tissue_csv_path, index=False)
                    print(f"  Saved feature importances for {tissue} to {tissue_csv_path}")
                    plt.plot(wavenumbers, importance_flat, label=f'{tissue} Importance', linewidth=1)
                else:
                    print(f"[ERROR] Length mismatch for tissue '{tissue}'. Cannot save/plot CSV/line.")
            plt.title(f'Feature Importance by Tissue Type (Best Iteration {best_iter_num} Model)')
            plt.xlabel('Wavenumber (cm$^{-1}$)')
            plt.ylabel('Mean Absolute Gradient')
            plt.legend(loc='upper right')
            plt.grid(True)
            all_tissues_plot_path = os.path.join(VIS_PATH, CONFIG['filenames']['featimp_all_tissues_plot'])
            plt.savefig(all_tissues_plot_path, dpi=300)
            plt.close()
            print(f"  Combined tissue importance plot saved to {all_tissues_plot_path}")

        except FileNotFoundError:
            print(f"[ERROR] Could not load model or scaler from BEST iteration ({best_iter_num}). Skipping feature importance.")
            model_load_path = os.path.join(RESULTS_BASE_PATH, f"iteration_{best_iter_num:02d}", CONFIG['filenames']['final_model'])
            scaler_load_path = os.path.join(RESULTS_BASE_PATH, f"iteration_{best_iter_num:02d}", CONFIG['filenames']['scaler'])
            print(f"  Expected model: {model_load_path}")
            print(f"  Expected scaler: {scaler_load_path}")
        except Exception as e:
            print(f"[ERROR] Failed during feature importance calculation: {e}")
            traceback.print_exc()
    else:
        print("[INFO] Could not determine best iteration or no iterations were successful. Skipping feature importance analysis.")


    # --- End ---
    script_end_time = time.time(); total_runtime = script_end_time - global_start_time
    print(f"\nTotal Script Runtime: {total_runtime:.2f} seconds ({(total_runtime)/60:.2f} minutes)")
    print(f"\nResults saved in: {RESULTS_BASE_PATH}")
    print("[INFO] Analysis complete.")
