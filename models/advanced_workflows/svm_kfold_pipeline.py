
import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt
import time
import seaborn as sns
import json
from collections import defaultdict, Counter
from typing import Optional, Dict, Any, Tuple, List

# Import necessary SKLearn components
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, StratifiedKFold, GroupKFold # Use GroupKFold for inner CV
from sklearn.pipeline import Pipeline # Use Pipeline instead of make_pipeline for more control
from sklearn.preprocessing import StandardScaler, OneHotEncoder # Need OneHotEncoder if adapting CNN load func
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import traceback
import gc # Garbage collector
import joblib

# ==============================================================================
# DATA LOADING AND SPLITTING FUNCTIONS 
# ==============================================================================
def load_data(main_data_path: str) -> Tuple[pd.DataFrame, pd.Series, np.ndarray, pd.DataFrame]:
    """ Loads and prepares Raman data, returning X, y, sample_ids, and the wide DataFrame."""
    print(f"[INFO] Loading data from: {main_data_path}")
    class_folders = os.listdir(main_data_path)
    class_folders_dict = {folder: os.listdir(os.path.join(main_data_path, folder))
                          for folder in class_folders if not folder.startswith('.') and os.path.isdir(os.path.join(main_data_path, folder))} # Added isdir check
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
            if 'xaxis' not in df.columns or 'raman' not in df.columns:
                print(f"[WARNING] Skipping {file_path}: Missing required columns 'xaxis' or 'raman'.")
                return None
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
        print(f"  Processing class: {class_name}")
        for sample_folder_name in class_folders_dict[class_name]:
            sample_folder_path = os.path.join(class_path, sample_folder_name)
            if os.path.isdir(sample_folder_path):
                aggregate_sample_folder(sample_folder_path, class_name, sample_folder_name, data_frames)

    if not data_frames: raise ValueError("No valid data loaded.")
    all_data = pd.concat(data_frames, ignore_index=True)

    # Filter out rows with missing or problematic values before processing
    all_data = all_data.dropna(subset=['label', 'sample_number', 'xaxis', 'raman'])
    all_data = all_data[pd.to_numeric(all_data['xaxis'], errors='coerce').notna()]
    all_data = all_data[pd.to_numeric(all_data['raman'], errors='coerce').notna()]
    all_data['xaxis'] = pd.to_numeric(all_data['xaxis'])
    all_data['raman'] = pd.to_numeric(all_data['raman'])

    all_data['label_sample'] = all_data['label'] + ' ' + all_data['sample_number']
    all_data['sample_id'] = all_data['label_sample'].apply(lambda x: x.split(' - ')[0] if isinstance(x, str) and ' - ' in x else 'unknown_sample')

    # Create mapping only from valid label_sample entries
    valid_label_samples = all_data[all_data['sample_id'] != 'unknown_sample']['label_sample'].unique()
    sample_id_map = all_data[all_data['label_sample'].isin(valid_label_samples)][['label_sample', 'sample_id']].drop_duplicates().set_index('label_sample')['sample_id']

    # Drop columns if they exist
    if 'sample_number' in all_data.columns: all_data.drop('sample_number', axis=1, inplace=True)
    if 'baseline' in all_data.columns: all_data.drop('baseline', axis=1, inplace=True)

    pivot_index_cols = ['label_sample', 'label', 'xaxis']
    if not all(col in all_data.columns for col in pivot_index_cols):
        raise ValueError(f"Cannot pivot: Missing columns. Have: {all_data.columns.tolist()}")

    # Ensure only unique index combinations before pivoting
    all_data_unique = all_data.drop_duplicates(subset=pivot_index_cols)

    try:
        reshaped_data_df = all_data_unique.set_index(pivot_index_cols)['raman'].unstack()
        reshaped_data_df = reshaped_data_df.reset_index() # Reset index to bring label_sample and label back
    except Exception as e:
        print(f"[ERROR] Pivoting failed: {e}")
        # Investigate duplicates if pivoting fails
        duplicates = all_data[all_data.duplicated(subset=pivot_index_cols, keep=False)]
        print("[DEBUG] Duplicate index entries found:")
        print(duplicates.sort_values(by=pivot_index_cols))
        raise e

    # Map sample_id and handle potential missing values robustly
    reshaped_data_df['sample_id'] = reshaped_data_df['label_sample'].map(sample_id_map)
    reshaped_data_df['sample_id'].fillna('unknown_sample', inplace=True)
    reshaped_data_df = reshaped_data_df[reshaped_data_df['sample_id'] != 'unknown_sample'] # Keep only rows with valid sample_id

    # Drop the temporary label_sample column
    reshaped_data_df = reshaped_data_df.drop('label_sample', axis=1)

    # Define feature columns after dropping non-feature cols
    feature_cols = [col for col in reshaped_data_df.columns if col not in ['label', 'sample_id']]
    reshaped_data_df[feature_cols] = reshaped_data_df[feature_cols].fillna(0) # Fill NaNs in feature columns

    X = reshaped_data_df[feature_cols]
    y = reshaped_data_df['label']
    sample_ids = reshaped_data_df['sample_id'].values # Get sample_ids corresponding to final X, y

    print(f"[INFO] Data loading complete. Features: {X.shape}, Labels: {y.shape}, Samples: {len(np.unique(sample_ids))}")
    # Ensure X columns are numeric for the scaler
    X = X.apply(pd.to_numeric, errors='coerce').fillna(0)
    return X, y, sample_ids, reshaped_data_df


def stratified_fixed_samples_per_class_split_train_test(
    X: pd.DataFrame, y: pd.Series, sample_ids: np.ndarray,
    test_samples_per_class: int,
    train_samples_per_class: int,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, np.ndarray, np.ndarray]: # Added sample ID return
    """ Performs the initial stratified split based on samples, returning sample IDs. """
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
    sample_ids_train_outer = sample_ids[train_mask] # Get corresponding sample IDs
    sample_ids_test_outer = sample_ids[test_mask]   # Get corresponding sample IDs


    total_test_samples_sel = len(test_samples_list); total_train_samples_sel = len(train_samples_list)
    print(f"\n[INFO] Initial Stratified Split Result:")
    print(f"  Unique Train Samples Selected: {total_train_samples_sel} (~{train_samples_per_class}/class)")
    print(f"  Unique Test Samples Selected: {total_test_samples_sel} (~{test_samples_per_class}/class)")
    print(f"  Resulting Train Spectra: {len(X_train_outer)}")
    print(f"  Resulting Test Spectra: {len(X_test_outer)}")

    if set(train_samples_list).intersection(set(test_samples_list)):
        print("[ERROR] Overlap detected between initial TRAIN and TEST sample sets!")

    # *** Return sample IDs for train/test sets ***
    return X_train_outer, X_test_outer, y_train_outer, y_test_outer, sample_ids_train_outer, sample_ids_test_outer

# ==============================================================================
# PLOTTING AND METRIC FUNCTIONS 
# ==============================================================================
def generate_per_class_accuracy_plot(path_for_saving: str, all_results: List[Dict[str, Any]],
                                     class_names: np.ndarray, model_type: str = "SVM") -> Optional[str]:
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
    ax.set_xlabel('Mean Sensitivity (Recall / Per-Class Accuracy)'); ax.set_ylabel('Tissue Type') # Added Per-Class Accuracy
    ax.set_title(f'Per-Class Performance - {model_type} (Stratified Split)')
    ax.set_xlim(0, 1.05); ax.grid(axis='x', linestyle='--', alpha=0.6)
    plt.figtext(0.5, 0.01, 'Error bars represent ±1 Standard Deviation across iterations', ha='center', fontsize=8)
    plt.tight_layout(rect=[0, 0.03, 1, 0.97])
    viz_file = os.path.join(viz_path, f'per_class_sensitivity_{model_type.lower().replace(" ","_")}.png')
    try:
        plt.savefig(viz_file, dpi=300); plt.close(fig); print(f"[INFO] Plot saved to {viz_file}")
    except Exception as e: print(f"[ERROR] Failed to save sensitivity plot: {e}"); plt.close(fig); return None
    try:
        accuracy_table = {'Tissue Type': class_names,
                          'Mean Sensitivity (Per-Class Accuracy/Recall)': [f"{np.mean(class_sensitivities.get(name, [np.nan])):.4f}" for name in class_names],
                          'Std Dev': [f"{np.std(class_sensitivities.get(name, [np.nan])):.4f}" for name in class_names]}
        table_file = os.path.join(viz_path, f'per_class_sensitivity_{model_type.lower().replace(" ","_")}.csv')
        pd.DataFrame(accuracy_table).to_csv(table_file, index=False); print(f"[INFO] Data table saved to {table_file}")
    except Exception as e: print(f"[ERROR] Failed to save sensitivity data table: {e}")
    return viz_file

def generate_confusion_matrix_heatmap(path_for_saving: str, avg_conf_mat: Optional[np.ndarray],
                                       class_names: np.ndarray, model_type: str = "SVM") -> Optional[str]:
    print(f"[INFO] Generating average confusion matrix heatmap for {model_type}...")
    viz_path = os.path.join(path_for_saving, "visualizations"); os.makedirs(viz_path, exist_ok=True)
    if avg_conf_mat is None or avg_conf_mat.shape != (len(class_names), len(class_names)):
        print("[ERROR] Skipping Confusion Matrix heatmap: Invalid or missing matrix."); return None
    fig, ax = plt.subplots(figsize=(10, 8)); row_sums = avg_conf_mat.sum(axis=1, keepdims=True)
    # Ensure row_sums has the right shape for broadcasting if needed, handle division by zero
    row_sums[row_sums == 0] = 1 # Avoid division by zero, result will be 0 anyway
    cm_normalized = avg_conf_mat / row_sums

    # Use percentage format for better readability of small values
    sns.heatmap(cm_normalized, annot=True, fmt='.1%', cmap='Blues', xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_title(f'Normalized Average Confusion Matrix ({model_type} - Sensitivity/Recall per True Class)')
    ax.set_ylabel('True Label'); ax.set_xlabel('Predicted Label')
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    plt.setp(ax.get_yticklabels(), rotation=0); plt.tight_layout()
    cm_file = os.path.join(viz_path, f'confusion_matrix_heatmap_{model_type.lower().replace(" ","_")}.png')
    try:
        plt.savefig(cm_file, dpi=300); plt.close(fig); print(f"[INFO] Heatmap saved to {cm_file}")
    except Exception as e: print(f"[ERROR] Failed to save confusion matrix heatmap: {e}"); plt.close(fig); return None
    return cm_file


# ==============================================================================
# *** SVM PIPELINE FUNCTION PER ITERATION ***
# ==============================================================================
def run_svm_pipeline_iteration(
        X: pd.DataFrame, y: pd.Series, sample_ids: np.ndarray,
        config: Dict[str, Any],
        iteration_num: int
    ) -> Optional[Dict[str, Any]]:
    """
    Runs a single iteration for the SVM pipeline:
    1. Initial Train/Test split based on samples.
    2. Preprocess (Scale) Train and Test sets.
    3. Perform GridSearchCV with GroupKFold on the Train set to find best hyperparameters.
    4. Train final model using best hyperparameters on the full Train set.
    5. Evaluate final model on the Test set.
    6. Calculate and store metrics.
    """
    # --- Get relevant config values ---
    split_config = config['data_split']
    svm_config = config['svm_params'] 
    paths_config = config['paths']
    filenames_config = config['filenames']
    cv_folds_gridsearch = svm_config.get('cv_folds_gridsearch', 5) # Folds for inner CV during GridSearch

    iteration_path = os.path.join(paths_config['results_base'], f"iteration_{iteration_num:02d}")
    os.makedirs(iteration_path, exist_ok=True)
    print(f"\n--- ITERATION {iteration_num}/{config['evaluation']['n_iterations']} --- Path: {iteration_path}")

    class_names = np.unique(y) # Get class names directly from y
    n_classes = len(class_names)

    # STEP 1: Initial Split (Using the consistent function)
    print("\n[STEP 1] Performing Initial Stratified Train/Test Split...")
    try:
        X_train_outer_pd, X_test_outer_pd, y_train_outer_pd, y_test_outer_pd, \
        sample_ids_train, sample_ids_test = \
            stratified_fixed_samples_per_class_split_train_test(
                X, y, sample_ids,
                test_samples_per_class=split_config['test_samples_per_class'],
                train_samples_per_class=split_config['train_samples_per_class'],
                random_state=iteration_num * config.get('random_seed_base', 42)
            )
    except ValueError as e:
        print(f"[ERROR] Iteration {iteration_num} failed during initial splitting: {e}")
        return None

    # STEP 2: Preprocessing (Scaling)
    print("\n[STEP 2] Preprocessing Outer Train/Test Data...")
    scaler = StandardScaler()
    # Fit scaler ONLY on the outer training data for this iteration
    X_train_outer_scaled = scaler.fit_transform(X_train_outer_pd)
    # Transform the outer test data using the SAME scaler
    X_test_outer_scaled = scaler.transform(X_test_outer_pd)
    print("  Outer features scaled.")

    scaler_save_path = os.path.join(iteration_path, filenames_config['scaler'])
    try:
        joblib.dump(scaler, scaler_save_path)
        print(f"  Scaler for iteration {iteration_num} saved to {scaler_save_path}")
    except Exception as e:
        print(f"[ERROR] Failed to save scaler for iteration {iteration_num}: {e}")

    # --------------------------------------
    # STEP 3: GridSearchCV with GroupKFold on Outer Training Set
    # --------------------------------------
    print(f"\n[STEP 3] Performing GridSearchCV with {cv_folds_gridsearch}-Fold GroupKFold...")

    # Define the pipeline
    pipeline = Pipeline([
        ('scaler', StandardScaler()), # Scaler is part of the pipeline for CV consistency
        ('svc', SVC(random_state=config.get('random_seed_base', 42), probability=True)) # Enable probability for potential future use
    ])

    # Define the parameter grid (adjust based on your needs)
    param_grid = {
        'svc__C': svm_config.get('C', [0.01, 0.1, 1, 10, 100]),
        'svc__gamma': svm_config.get('gamma', [1, 0.1, 0.001, 'scale', 'auto']),
        'svc__kernel': svm_config.get('kernel', ['linear', 'rbf']),
        'svc__degree': svm_config.get('degree', [2, 3]) # Only relevant for 'poly' kernel
    }
    # Filter degree if poly is not in kernel list
    if 'poly' not in param_grid['svc__kernel']:
        del param_grid['svc__degree']

    # Use GroupKFold for cross-validation within GridSearchCV
    # It ensures that all spectra from the same sample are in the same fold
    group_kfold = GroupKFold(n_splits=cv_folds_gridsearch)

    # Setup GridSearchCV
    gs_svm = GridSearchCV(
        pipeline,
        param_grid,
        cv=group_kfold, # Use GroupKFold
        scoring='accuracy', # Or another appropriate metric
        n_jobs=-1, # Use all available CPU cores
        verbose=1 # Set to 1 or higher to see grid search progress
    )

    # Run GridSearchCV on the outer training data, providing sample IDs as groups
    # NOTE: GridSearchCV uses the scaler defined *within* the pipeline for CV
    print("  Starting GridSearchCV fit...")
    gs_svm.fit(X_train_outer_scaled, y_train_outer_pd, groups=sample_ids_train)

    print(f"  Best Parameters found by GridSearchCV: {gs_svm.best_params_}")
    print(f"  Best CV Score (Accuracy) from GridSearchCV: {gs_svm.best_score_:.4f}")

    best_svm_model = gs_svm.best_estimator_
    train_accuracy_final = best_svm_model.score(X_train_outer_scaled, y_train_outer_pd)
    print(f"  Best Model Training Accuracy: {train_accuracy_final:.4f}")

    # STEP 4: Evaluate Final Model (Best Estimator from GridSearch)
    print("\n[STEP 4] Evaluating Best Model from GridSearch on Outer Test Set...")
    y_pred_test = best_svm_model.predict(X_test_outer_scaled)
    test_accuracy = accuracy_score(y_test_outer_pd, y_pred_test)
    print(f"  Test Accuracy: {test_accuracy:.4f}")

    # STEP 5: Calculate & Store Metrics
    print("\n[STEP 5] Calculating Performance Metrics...")
    report_str = classification_report(
        y_test_outer_pd, y_pred_test, labels=class_names, target_names=class_names, zero_division=0)
    conf_mat = confusion_matrix(y_test_outer_pd, y_pred_test, labels=class_names)
    test_sensitivities, test_specificities = [], []; mean_test_sensitivity=np.nan; mean_test_specificity=np.nan

    try:
        # Ensure conf_mat has the expected shape based on all possible class_names
        # Pad if necessary (if a class was absent in test set for this iter)
        cm_full = np.zeros((n_classes, n_classes), dtype=int)
        present_labels, present_indices = np.unique(y_test_outer_pd, return_inverse=True)
        global_indices = [np.where(class_names == lbl)[0][0] for lbl in present_labels]

        # Create mapping from local index (in conf_mat) to global index (in cm_full)
        local_to_global = {local_idx: global_idx for local_idx, global_idx in enumerate(global_indices)}

        for r_local, r_global in local_to_global.items():
            for c_local, c_global in local_to_global.items():
                if r_local < conf_mat.shape[0] and c_local < conf_mat.shape[1]:
                    cm_full[r_global, c_global] = conf_mat[r_local, c_local]

        # Now calculate metrics using the full confusion matrix
        for c_idx in range(n_classes):
            TP = cm_full[c_idx, c_idx]
            FN = np.sum(cm_full[c_idx, :]) - TP
            FP = np.sum(cm_full[:, c_idx]) - TP
            TN = np.sum(cm_full) - (TP + FN + FP)
            sens = TP / (TP + FN) if (TP + FN) > 0 else 0.0
            spec = TN / (TN + FP) if (TN + FP) > 0 else 0.0
            test_sensitivities.append(sens)
            test_specificities.append(spec)

        mean_test_sensitivity=np.mean([s for s in test_sensitivities if not np.isnan(s)]) # Handle potential NaNs if a class never appears
        mean_test_specificity=np.mean([s for s in test_specificities if not np.isnan(s)])
        print(f"\n  Mean Test Sensitivity (Recall): {mean_test_sensitivity:.4f}"); print(f"  Mean Test Specificity: {mean_test_specificity:.4f}")
    except Exception as e: print(f"[ERROR] Calculating sensitivity/specificity failed: {e}")
    
    cv_results = gs_svm.cv_results_
    detailed_cv_results = {
        'params': cv_results['params'],
        'mean_test_score': cv_results['mean_test_score'].tolist(), # Convert numpy array
        'std_test_score': cv_results['std_test_score'].tolist()   # Convert numpy array
    }

    iteration_result = {
        'iteration': iteration_num,
        'best_cv_score': float(gs_svm.best_score_),
        'best_params': gs_svm.best_params_,
        # Final Model Test Results
        'detailed_cv_results': detailed_cv_results,
        'train_accuracy_final': float(train_accuracy_final),
        'test_accuracy': float(test_accuracy),
        'mean_test_sensitivity': float(mean_test_sensitivity) if not np.isnan(mean_test_sensitivity) else None,
        'mean_test_specificity': float(mean_test_specificity) if not np.isnan(mean_test_specificity) else None,
        'test_sensitivities': [float(s) if not np.isnan(s) else 0.0 for s in test_sensitivities], # Store individual sensitivities
        'test_specificities': [float(s) if not np.isnan(s) else 0.0 for s in test_specificities], # Store individual specificities
        'test_confusion_matrix': cm_full.tolist(), # Store the full matrix
        'test_classification_report': report_str,
    }
    results_file = os.path.join(iteration_path, filenames_config['iteration_results'])
    try:
        with open(results_file, 'w') as f: json.dump(iteration_result, f, indent=4, cls=NpEncoder)
        print(f"[INFO] Iteration {iteration_num} results saved to {results_file}")
    except Exception as e: print(f"[ERROR] Failed to serialize results for iter {iteration_num}: {e}")

    # *** Save the best model from this iteration's GridSearchCV ***
    final_model_save_path = os.path.join(iteration_path, filenames_config['final_model'])
    try:
        joblib.dump(best_svm_model, final_model_save_path)
        print(f"  Best SVM model for iteration {iteration_num} saved to {final_model_save_path}")
    except Exception as e:
        print(f"[ERROR] Failed to save final model for iteration {iteration_num}: {e}")


    # No training history plot for SVM GridSearch in this structure
    print("\n[STEP 6] Completed metric calculation and saving.")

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
            if np.isinf(obj): return None # Handle infinity
            return float(obj)
        elif isinstance(obj, np.ndarray): return obj.tolist()
        elif pd.isna(obj): return None
        # Add handling for SVC parameters which might not be standard JSON types
        elif isinstance(obj, (SVC)): return str(obj) # Store as string representation
        else: return super(NpEncoder, self).default(obj)





# ==============================================================================
# FEATURE IMPORTANCE FUNCTION (SVM Specific - Handles OvR/OvO - Saves Per-Class Approx for OvO)
# ==============================================================================
def compute_svm_feature_importance(model, feature_names, path_for_saving, iteration_num, fold_num=None):
    """
    Computes and saves feature importance coefficients for a linear SVM model.
    Handles both One-vs-Rest (OvR) and One-vs-One (OvO) multi-class strategies.
    For OvR, saves raw coefficients per class (vs Rest).
    For OvO, saves the AVERAGE ABSOLUTE coefficients involving each class across relevant pairwise classifiers.
    """
    iter_path = os.path.join(path_for_saving, f"iteration_{iteration_num:02d}")
    feat_imp_path = os.path.join(iter_path, "feature_importance")
    if fold_num is not None:
        feat_imp_path = os.path.join(feat_imp_path, f"fold_{fold_num}") # Subfolder for fold importances
    os.makedirs(feat_imp_path, exist_ok=True)

    fold_str = f"Fold {fold_num}" if fold_num is not None else f"Iteration {iteration_num} (Final Best)"
    print(f"[INFO] Calculating feature importance for {fold_str}...")

    # Extract SVC model, whether from Pipeline or direct
    svc_model = None
    if isinstance(model, Pipeline) and 'svc' in model.named_steps:
        svc_model = model.named_steps['svc']
    elif isinstance(model, SVC):
        svc_model = model

    if svc_model and hasattr(svc_model, 'kernel') and svc_model.kernel == 'linear':
        if hasattr(svc_model, 'coef_'):
            coefficients = svc_model.coef_
            model_classes = svc_model.classes_
            n_classes = len(model_classes)
            n_features = len(feature_names)

            if coefficients.shape[1] != n_features:
                print(f"[ERROR] {fold_str}: Mismatch between coefficient columns ({coefficients.shape[1]}) and feature names ({n_features}).")
                return
            if n_classes < 2:
                print(f"[WARNING] {fold_str}: SVM model has less than 2 classes.")
                return

            file_suffix = f"_iter_{iteration_num:02d}"
            if fold_num is not None:
                file_suffix += f"_fold_{fold_num}"

            expected_ovo_rows = n_classes * (n_classes - 1) // 2

            if coefficients.shape[0] == 1: # Binary
                print(f"  {fold_str}: Binary classification detected.")
                # ... (same binary handling as before) ...
                importance = coefficients[0]
                df_importance = pd.DataFrame({'Feature': feature_names, 'Importance': importance})
                df_importance['Abs_Importance'] = df_importance['Importance'].abs()
                df_importance = df_importance.sort_values(by='Abs_Importance', ascending=False)
                class_label_str = f"{model_classes[1]}_vs_{model_classes[0]}"
                csv_filename = f"feature_importance_{class_label_str}{file_suffix}.csv"
                csv_path = os.path.join(feat_imp_path, csv_filename)
                df_importance[['Feature', 'Importance']].to_csv(csv_path, index=False)
                print(f"  {fold_str}: Linear SVM feature importance saved to {csv_path}")


            elif coefficients.shape[0] == n_classes: # Multi-class (OvR)
                print(f"  {fold_str}: Multi-class (One-vs-Rest) detected. Saving importance per class...")
                for class_index, class_label in enumerate(model_classes):
                    # ... (same OvR handling as before) ...
                    importance = coefficients[class_index]
                    df_importance = pd.DataFrame({'Feature': feature_names, 'Importance': importance})
                    df_importance['Abs_Importance'] = df_importance['Importance'].abs()
                    df_importance = df_importance.sort_values(by='Abs_Importance', ascending=False)
                    safe_class_label = str(class_label).replace(' ', '_').replace('/', '_')
                    csv_filename = f"feature_importance_{safe_class_label}_vs_Rest{file_suffix}.csv"
                    csv_path = os.path.join(feat_imp_path, csv_filename)
                    df_importance[['Feature', 'Importance']].to_csv(csv_path, index=False)


            elif coefficients.shape[0] == expected_ovo_rows: # Multi-class (OvO)
                # *** MODIFIED OvO HANDLING ***
                print(f"  {fold_str}: Multi-class (One-vs-One) detected. Saving AVG ABSOLUTE importance PER CLASS...")
                class_importances = {cls_label: [] for cls_label in model_classes}
                classifier_index = 0
                # Iterate through all unique pairs of classes
                for i in range(n_classes):
                    for j in range(i + 1, n_classes):
                        class_label_i = model_classes[i]
                        class_label_j = model_classes[j]
                        # Get coefficients for the i vs j classifier
                        pair_coeffs = coefficients[classifier_index]
                        # Add absolute coefficients to the list for both classes involved
                        class_importances[class_label_i].append(np.abs(pair_coeffs))
                        class_importances[class_label_j].append(np.abs(pair_coeffs))
                        classifier_index += 1

                # Average the absolute coefficients for each class and save
                for class_label, coeff_list in class_importances.items():
                    if not coeff_list: continue # Should not happen if n_classes >= 2
                    # Calculate mean across the relevant pairwise classifiers
                    avg_abs_importance = np.mean(np.array(coeff_list), axis=0)
                    df_importance = pd.DataFrame({'Feature': feature_names, f'Avg_Abs_Importance_{class_label}': avg_abs_importance})
                    df_importance = df_importance.sort_values(by=f'Avg_Abs_Importance_{class_label}', ascending=False)
                    safe_class_label = str(class_label).replace(' ', '_').replace('/', '_')
                    # Update filename to reflect the aggregation method
                    csv_filename = f"feature_importance_OvO_AvgAbs_{safe_class_label}{file_suffix}.csv"
                    csv_path = os.path.join(feat_imp_path, csv_filename)
                    df_importance.to_csv(csv_path, index=False)
                    # print(f"    - Saved Avg Abs OvO importance for class '{class_label}' to {csv_path}")

            else:
                 print(f"[WARNING] {fold_str}: Unexpected shape for SVM model coefficients ({coefficients.shape}).")
        else:
            print(f"[WARNING] {fold_str}: Linear SVM model has no 'coef_' attribute.")
    else:
        print(f"[INFO] {fold_str}: Feature importance extraction skipped (not linear SVM).")


# ==============================================================================
# MAIN EXECUTION BLOCK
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
            "train_samples_per_class": 5, # Samples used for outer training set per class
        },
        "svm_params": { # *** SVM Specific Parameters ***
             "cv_folds_gridsearch": 5, # Inner K-Fold for GridSearchCV
             # Define the grid search parameters here
             "C": [0.0001,0.001,0.01, 0.1, 1, 10,100,1000],
             #"gamma": [0.01, 0.1, 1, 'scale', 'auto'],
             "kernel": ['linear'],
             #"degree": [2, 3] # Only used if kernel='poly' is included
        },
        "evaluation": {
            "n_iterations": 30,
        },
        "filenames": {
             "final_model": "best_svm_model_iter.joblib", # Model from GridSearchCV for the iteration
             "scaler": "scaler_iter.joblib",
             "iteration_results": "iteration_results_svm.json",
             "final_summary": "final_summary_results_svm.json",
             "sensitivity_plot": "final_sensitivity_plot_svm.png",
             "sensitivity_data": "final_sensitivity_data_svm.csv",
             "cm_plot": "final_confusion_matrix_svm.png",
        },
        "random_seed_base": 42,
        "notes": "SVM Pipeline. Outer loop: 5(Tr)/1(Te) sample split per class. Inner: GridSearchCV with 5-fold GroupKFold on Train set. Final model for iteration is best from GridSearch. Eval on 1Te set. Feature Importance calculated on BEST iteration's model (if linear).",
    }
    # --- End Configuration ---
    filenames_config = CONFIG['filenames'] 

    print("=" * 70)
    print(f"SVM PIPELINE (Structure based on CNN KFold Paper Strategy)") # *** Updated Model Type ***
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
        # Assuming load_data returns numeric features directly
        X_data, y_data, sample_ids_data, reshaped_data_df = load_data(CONFIG['paths']['data'])
        feature_names = X_data.columns.tolist() # Store feature names
        n_classes_data = len(np.unique(y_data))
        class_names_global = np.unique(y_data)
        print(f"[INFO] Dataset contains {n_classes_data} classes.")
    except Exception as e: print(f"\n[FATAL ERROR] during data loading: {e}"); traceback.print_exc(); exit(1)

    required_samples = (CONFIG['data_split']['test_samples_per_class'] +
                        CONFIG['data_split']['train_samples_per_class'])
    if not check_samples_per_class(y_data, sample_ids_data, required_samples): exit(1)

    # Encoder is not needed for SVM's default label handling
    print("[INFO] Data ready for SVM pipeline.")

    print("\n--- Starting Pipeline Iterations ---")
    all_iteration_results = []
    num_iterations = CONFIG['evaluation']['n_iterations']
    global_start_time = time.time()

    for i in range(1, num_iterations + 1):
        iter_start_time = time.time()
        # *** Call the SVM pipeline function ***
        iteration_result = run_svm_pipeline_iteration(
            X=X_data, y=y_data, sample_ids=sample_ids_data,
            config=CONFIG, iteration_num=i
        )
        iter_end_time = time.time()
        if iteration_result:
            all_iteration_results.append(iteration_result)
            test_acc = iteration_result.get('test_accuracy', np.nan)
            cv_acc = iteration_result.get('best_cv_score', np.nan)
            best_params_iter = iteration_result.get('best_params', {})
            print(f"[INFO] Iteration {i} completed in {iter_end_time - iter_start_time:.2f} seconds. Best CV Acc: {cv_acc:.4f}, Test Acc: {test_acc:.4f}.")
            print(f"  Best params this iter: {best_params_iter}")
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

        # Find Best Iteration (based on test accuracy)
        best_accuracy = -1.0
        # If using test loss, initialize best_loss = float('inf')
        for iter_res in all_iteration_results:
            current_iter = iter_res.get('iteration', -1)
            current_acc = iter_res.get('test_accuracy')
            # current_loss = iter_res.get('test_loss') # Add if calculating/storing SVM loss
            if current_acc is not None and not np.isnan(current_acc):
                if current_acc > best_accuracy:
                    best_accuracy = current_acc
                    best_iter_num = current_iter
                # Add tie-breaking logic if needed (e.g., using lowest loss or CV score)

        if best_iter_num != -1: print(f"\n[INFO] Best iteration identified: {best_iter_num} (Test Accuracy: {best_accuracy:.4f})")
        else: print("[WARNING] Could not determine best iteration. Feature importance may fail or use last available.")
        if best_iter_num == -1 and all_iteration_results: best_iter_num = all_iteration_results[-1].get('iteration', -1) # Fallback to last

        # Aggregation Code
        def safe_mean_std(data):
             if not data: return np.nan, np.nan
             data_clean = [x for x in data if x is not None and not np.isnan(x)]
             if not data_clean: return np.nan, np.nan
             return np.mean(data_clean), np.std(data_clean)

        test_accuracies = [res.get('test_accuracy') for res in all_iteration_results]
        test_sens_mean = [res.get('mean_test_sensitivity') for res in all_iteration_results]
        test_spec_mean = [res.get('mean_test_specificity') for res in all_iteration_results]
        best_cv_scores = [res.get('best_cv_score') for res in all_iteration_results] # Get best CV score from each iter
        final_train_accuracies = [res.get('train_accuracy_final') for res in all_iteration_results]

        test_acc_mean, test_acc_std = safe_mean_std(test_accuracies)
        test_sens_mean, test_sens_std = safe_mean_std(test_sens_mean)
        test_spec_mean, test_spec_std = safe_mean_std(test_spec_mean)
        cv_score_mean, cv_score_std = safe_mean_std(best_cv_scores) # Mean of the best CV scores
        final_train_acc_mean, final_train_acc_std = safe_mean_std(final_train_accuracies)


        print(f"\nOverall Performance Metrics (Mean ± Std Dev over {num_successful_iterations} iterations):")
        print(f"  Avg Final Train Accuracy: {final_train_acc_mean:.4f} ± {final_train_acc_std:.4f}")
        print(f"  TEST Accuracy:         {test_acc_mean:.4f} ± {test_acc_std:.4f}")
        print(f"  TEST Mean Sensitivity: {test_sens_mean:.4f} ± {test_sens_std:.4f}")
        print(f"  TEST Mean Specificity: {test_spec_mean:.4f} ± {test_spec_std:.4f}")
        print(f"  Avg Best CV Score:   {cv_score_mean:.4f} ± {cv_score_std:.4f}")

        # Aggregate best parameters frequency
        all_best_params = [json.dumps(res['best_params'], sort_keys=True) for res in all_iteration_results if 'best_params' in res]
        param_counts = Counter(all_best_params)
        print("\nMost Common Best Hyperparameter Sets:")
        for params_json, count in param_counts.most_common(5): # Show top 5 combinations
            print(f"  Count: {count} -> Params: {params_json}")
        most_common_params_str = param_counts.most_common(1)[0][0] if param_counts else "{}"
        most_common_params = json.loads(most_common_params_str)


        # Per-class aggregation
        per_class_results = {name: {'sensitivities': [], 'specificities': []} for name in class_names_global}
        for res in all_iteration_results:
             # Ensure the keys exist and the lists have the correct length
             if ('test_sensitivities' in res and isinstance(res['test_sensitivities'], list) and len(res['test_sensitivities']) == len(class_names_global) and
                 'test_specificities' in res and isinstance(res['test_specificities'], list) and len(res['test_specificities']) == len(class_names_global)):
                 for i_cls, name in enumerate(class_names_global):
                     sens_val = res['test_sensitivities'][i_cls]
                     spec_val = res['test_specificities'][i_cls]
                     # Check for None or NaN before appending
                     if sens_val is not None and not np.isnan(sens_val):
                         per_class_results[name]['sensitivities'].append(sens_val)
                     if spec_val is not None and not np.isnan(spec_val):
                         per_class_results[name]['specificities'].append(spec_val)

        print("\nPer-Class TEST Performance (Mean ± Std Dev):")
        per_class_summary_agg = {}
        for name in class_names_global:
            sens = per_class_results[name]['sensitivities']; spec = per_class_results[name]['specificities']
            mean_s, std_s = safe_mean_std(sens); mean_p, std_p = safe_mean_std(spec)
            print(f"  {name}:\n    Sensitivity (Per-Class Accuracy/Recall): {mean_s:.4f} ± {std_s:.4f}\n    Specificity: {mean_p:.4f} ± {std_p:.4f}")
            per_class_summary_agg[name] = {
                'sensitivity_mean': mean_s, 'sensitivity_std': std_s,
                'specificity_mean': mean_p, 'specificity_std': std_p
            }
            
    print("\n" + "="*30 + " ANALYSIS OF 'C' PERFORMANCE (CV & FINAL TEST ACCURACY) " + "="*30)
    if not all_iteration_results:
        print("[INFO] No iterations completed, skipping C parameter analysis.")
    else:
        # --- Aggregate CV scores for each C value TESTED ---
        all_cv_scores_per_c = defaultdict(list)
        # --- Aggregate TEST scores for each C value CHOSEN AS BEST ---
        c_value_test_performance = defaultdict(list)
        c_values_tested = set()

        for iter_res in all_iteration_results:
            # Aggregate CV Scores for *all* tested C values in this iteration
            if 'detailed_cv_results' in iter_res:
                cv_data = iter_res['detailed_cv_results']
                try:
                    for params, mean_score in zip(cv_data['params'], cv_data['mean_test_score']):
                        # Only consider linear kernel results if other kernels were somehow tested
                        if 'svc__kernel' in params and params['svc__kernel'] == 'linear' and 'svc__C' in params:
                            c_val = params['svc__C']
                            # Ensure score is valid before adding
                            if mean_score is not None and not np.isnan(mean_score):
                                all_cv_scores_per_c[c_val].append(mean_score)
                                c_values_tested.add(c_val)
                except KeyError as e:
                    print(f"[WARNING] Iteration {iter_res.get('iteration', 'N/A')} missing expected key in detailed_cv_results: {e}")
                except Exception as e:
                     print(f"[WARNING] Error processing detailed_cv_results for Iteration {iter_res.get('iteration', 'N/A')}: {e}")


            # Aggregate Test Accuracy based on the BEST C chosen in this iteration
            if ('best_params' in iter_res and
                'svc__C' in iter_res['best_params'] and
                'test_accuracy' in iter_res and
                iter_res['best_params'].get('svc__kernel') == 'linear' and # Ensure best was linear
                iter_res['best_params']['svc__C'] is not None and
                iter_res['test_accuracy'] is not None and
                not np.isnan(iter_res['test_accuracy'])):

                best_c_val = iter_res['best_params']['svc__C']
                test_acc = iter_res['test_accuracy']
                c_value_test_performance[best_c_val].append(test_acc)
                c_values_tested.add(best_c_val) # Also add chosen C to the set

        if len(c_values_tested) > 0: # Check if any C values were processed
            print("[INFO] Analyzing impact of 'C' parameter on Mean CV Score (during GridSearch) and Mean Final Test Accuracy (when chosen as best)...")
            c_values_sorted = sorted(list(c_values_tested))
            summary_combined_c_data = []

            # --- Print Header ---
            header = f"{'C Value':<12} | {'Avg CV Score':<15} | {'Std Dev CV Score':<18} | {'Times Chosen':<12} | {'Mean Test Acc':<15} | {'Std Dev Test Acc':<15}"
            print(header)
            print(f"{'-'*12} | {'-'*15} | {'-'*18} | {'-'*12} | {'-'*15} | {'-'*15}")

            # --- Populate and Print Table ---
            #plot_data = defaultdict(lambda: {'cv_means': [], 'cv_stds': [], 'test_means': [], 'test_stds': [], 'c_values': []})
            plot_data = {
                'cv': {'c_values': [], 'means': [], 'stds': []},
                'test': {'c_values': [], 'means': [], 'stds': [], 'counts': []}
            }

            for c in c_values_sorted:
                cv_scores = all_cv_scores_per_c.get(c, [])
                test_scores = c_value_test_performance.get(c, []) # Scores when this C was BEST

                mean_cv, std_cv = safe_mean_std(cv_scores)
                mean_test, std_test = safe_mean_std(test_scores) # Will be NaN if never chosen
                count_chosen = len(test_scores)

                print(f"{c:<12} | {mean_cv:<15.4f} | {std_cv:<18.4f} | {count_chosen:<12} | {mean_test if not np.isnan(mean_test) else 'N/A':<15} | {std_test if not np.isnan(std_test) else 'N/A':<15}")

                summary_combined_c_data.append({
                    'C_Value': c,
                    'Mean_CV_Score': mean_cv, 'Std_Dev_CV_Score': std_cv,
                    'Times_Chosen_As_Best': count_chosen,
                    'Mean_Test_Accuracy_When_Best': mean_test, 'Std_Dev_Test_Accuracy_When_Best': std_test
                })

                # Prepare data for plotting (only plot if we have results)
                if not np.isnan(mean_cv):
                    plot_data['cv']['c_values'].append(c)
                    plot_data['cv']['means'].append(mean_cv)
                    plot_data['cv']['stds'].append(std_cv if not np.isnan(std_cv) else 0)
                if not np.isnan(mean_test):
                     plot_data['test']['c_values'].append(c)
                     plot_data['test']['means'].append(mean_test)
                     plot_data['test']['stds'].append(std_test if not np.isnan(std_test) else 0)
                     plot_data['test']['counts'].append(count_chosen) # Store counts for annotation


            # --- Save Combined C parameter summary data ---
            try:
                df_c_combined_summary = pd.DataFrame(summary_combined_c_data)
                c_combined_summary_path = os.path.join(VIS_PATH, "c_parameter_combined_performance.csv")
                df_c_combined_summary.to_csv(c_combined_summary_path, index=False)
                print(f"[INFO] Combined C parameter performance summary saved to {c_combined_summary_path}")
            except Exception as e:
                print(f"[ERROR] Could not save combined C parameter summary CSV: {e}")

            # --- Plotting Combined C parameter impact ---
            if len(c_values_sorted) > 1:
                try:
                    fig, ax1 = plt.subplots(figsize=(12, 7))

                    # Plot CV Accuracy
                    color1 = 'tab:blue'
                    ax1.set_xlabel('SVM Regularization Parameter (C) - Log Scale')
                    ax1.set_ylabel('Mean CV Accuracy (GridSearchCV)', color=color1)
                    ax1.errorbar(plot_data['cv']['c_values'], plot_data['cv']['means'], yerr=plot_data['cv']['stds'],
                                 fmt='-o', capsize=5, label='Mean CV Accuracy', color=color1, markersize=8)
                    ax1.tick_params(axis='y', labelcolor=color1)
                    ax1.set_xscale('log')
                    ax1.grid(True, which="both", ls="--", alpha=0.3)

                    # Create a second y-axis for Test Accuracy
                    ax2 = ax1.twinx()
                    color2 = 'tab:red'
                    ax2.set_ylabel('Mean Test Accuracy (When Chosen)', color=color2)
                    ax2.errorbar(plot_data['test']['c_values'], plot_data['test']['means'], yerr=plot_data['test']['stds'],
                                 fmt='--s', capsize=5, label='Mean Test Accuracy (When Chosen)', color=color2, markersize=8)
                    ax2.tick_params(axis='y', labelcolor=color2)

                    # Add counts annotation for test accuracy points
                    for i, c in enumerate(plot_data['test']['c_values']):
                        mean_val = plot_data['test']['means'][i]
                        std_val = plot_data['test']['stds'][i]
                        count = plot_data['test']['counts'][i]
                        # Adjust vertical position slightly based on std dev to avoid overlap
                        va_pos = mean_val + std_val * 0.5 + 0.001
                        ax2.text(c, va_pos , f'n={count}', ha='center', va='bottom', fontsize=9, color=color2)


                    # Combine legends
                    lines, labels = ax1.get_legend_handles_labels()
                    lines2, labels2 = ax2.get_legend_handles_labels()
                    ax2.legend(lines + lines2, labels + labels2, loc='lower right')

                    plt.title('SVM Parameter C: Mean CV Accuracy vs. Mean Final Test Accuracy')
                    fig.tight_layout() # otherwise the right y-label might be slightly clipped
                    c_combined_plot_path = os.path.join(VIS_PATH, "c_parameter_combined_performance_plot.png")
                    plt.savefig(c_combined_plot_path, dpi=300)
                    plt.close(fig) # Close the figure
                    print(f"[INFO] Combined C parameter performance plot saved to {c_combined_plot_path}")

                except Exception as e:
                    print(f"[ERROR] Could not generate or save combined C parameter plot: {e}")
                    if 'fig' in locals(): plt.close(fig) # Ensure plot is closed if error occurs after fig creation

            else:
                 print("[INFO] Skipping combined C parameter plot: Only one unique C value was tested/selected.")

        else:
             print("[WARNING] No valid data found to analyze 'C' parameter impact.")
            
        
        
        
    # print("\n" + "="*30 + " ANALYSIS OF 'C' PERFORMANCE DURING GRIDSEARCH CV " + "="*30)
    # if not all_iteration_results:
    #     print("[INFO] No iterations completed, skipping GridSearch CV performance analysis.")
    # else:
    #     # Aggregate CV scores for each C value tested across all iterations
    #     all_cv_scores_per_c = defaultdict(list)
    #     c_values_tested = set() # Keep track of all C values encountered

    #     for iter_res in all_iteration_results:
    #         if 'detailed_cv_results' in iter_res:
    #             cv_data = iter_res['detailed_cv_results']
    #             try:
    #                 # Iterate through each parameter combination tested in this iteration's grid search
    #                 for params, mean_score in zip(cv_data['params'], cv_data['mean_test_score']):
    #                     if 'svc__kernel' in params and params['svc__kernel'] == 'linear' and 'svc__C' in params:
    #                         c_val = params['svc__C']
    #                         all_cv_scores_per_c[c_val].append(mean_score)
    #                         c_values_tested.add(c_val)
    #             except KeyError as e:
    #                 print(f"[WARNING] Iteration {iter_res.get('iteration', 'N/A')} missing expected key in detailed_cv_results: {e}")
    #             except Exception as e:
    #                 print(f"[WARNING] Error processing detailed_cv_results for Iteration {iter_res.get('iteration', 'N/A')}: {e}")

    #     if len(all_cv_scores_per_c) > 1:
    #         print("[INFO] Analyzing impact of 'C' parameter based on *mean CV scores* from GridSearchCV...")
    #         c_values_sorted_cv = sorted(list(c_values_tested)) # Sort the unique C values found
    #         c_means_cv = []
    #         c_stds_cv = []
    #         c_counts_cv = []

    #         print(f"{'C Value':<10} | {'Avg CV Score':<15} | {'Std Dev CV Score':<18} | {'Num Times Tested':<15}")
    #         print(f"{'-'*10} | {'-'*15} | {'-'*18} | {'-'*15}")

    #         summary_cv_c_data = []
    #         for c in c_values_sorted_cv:
    #             scores = all_cv_scores_per_c.get(c, []) # Get scores for this C, default to empty list
    #             if scores:
    #                 mean_cv_score, std_cv_score = safe_mean_std(scores)
    #                 count = len(scores)
    #                 c_means_cv.append(mean_cv_score)
    #                 c_stds_cv.append(std_cv_score)
    #                 c_counts_cv.append(count)
    #                 print(f"{c:<10} | {mean_cv_score:<15.4f} | {std_cv_score:<18.4f} | {count:<15}")
    #                 summary_cv_c_data.append({'C_Value': c, 'Mean_CV_Score': mean_cv_score, 'Std_Dev_CV_Score': std_cv_score, 'Times_Tested': count})
    #             else:
    #                 # Append placeholders if a C value somehow didn't get scores (shouldn't happen with this logic)
    #                 c_means_cv.append(np.nan)
    #                 c_stds_cv.append(np.nan)
    #                 c_counts_cv.append(0)
    #                 print(f"{c:<10} | {'N/A':<15} | {'N/A':<18} | {0:<15}")
    #                 summary_cv_c_data.append({'C_Value': c, 'Mean_CV_Score': np.nan, 'Std_Dev_CV_Score': np.nan, 'Times_Tested': 0})

    #         # Save C parameter CV performance summary data
    #         try:
    #             df_c_cv_summary = pd.DataFrame(summary_cv_c_data)
    #             c_cv_summary_path = os.path.join(VIS_PATH, "c_parameter_gridsearch_cv_performance.csv")
    #             df_c_cv_summary.to_csv(c_cv_summary_path, index=False)
    #             print(f"[INFO] C parameter GridSearch CV performance summary saved to {c_cv_summary_path}")
    #         except Exception as e:
    #             print(f"[ERROR] Could not save C parameter GridSearch CV summary CSV: {e}")

    #         # --- Plotting C parameter CV performance ---
    #         try:
    #             plt.figure(figsize=(10, 6))
    #             # Filter out potential NaNs if a C value somehow had no scores
    #             valid_indices = [i for i, m in enumerate(c_means_cv) if not np.isnan(m)]
    #             c_values_plot = [c_values_sorted_cv[i] for i in valid_indices]
    #             c_means_plot = [c_means_cv[i] for i in valid_indices]
    #             c_stds_plot = [c_stds_cv[i] if not np.isnan(c_stds_cv[i]) else 0 for i in valid_indices] # Replace NaN std with 0 for plotting

    #             plt.errorbar(c_values_plot, c_means_plot, yerr=c_stds_plot, fmt='-o', capsize=5, marker='o', linestyle='-', markersize=8)
    #             plt.xscale('log') # Use log scale for C values
    #             plt.xlabel('SVM Regularization Parameter (C) - Log Scale')
    #             plt.ylabel('Mean Cross-Validation Accuracy (GridSearchCV)')
    #             plt.title('Impact of SVM Parameter C on Mean CV Accuracy during GridSearchCV (± Std Dev)')
    #             plt.grid(True, which="both", ls="--", alpha=0.6)
    #             plt.ylim(min(c_means_plot) - max(c_stds_plot)*1.5 if c_means_plot else 0.8 , 1.05) # Adjust y-limits

    #             c_cv_plot_path = os.path.join(VIS_PATH, "c_parameter_gridsearch_cv_performance_plot.png")
    #             plt.savefig(c_cv_plot_path, dpi=300)
    #             plt.close()
    #             print(f"[INFO] C parameter GridSearch CV performance plot saved to {c_cv_plot_path}")
    #         except Exception as e:
    #             print(f"[ERROR] Could not generate or save C parameter CV plot: {e}")
    #             plt.close()

    #     elif len(c_values_tested) <= 1:
    #         print("[INFO] Skipping GridSearch CV 'C' parameter analysis: Only one unique C value was tested across all iterations.")
    #     else:
    #         print("[WARNING] No valid detailed CV results found to analyze 'C' parameter impact during GridSearch.")    
    #   # ==============================================================================
    #     # HYPERPARAMETER ANALYSIS ('C' Parameter)
    #     # ==============================================================================
    #     print("\n" + "="*30 + " HYPERPARAMETER ANALYSIS ('C' Parameter) " + "="*30)
    #     c_value_performance = defaultdict(list)
    #     valid_results_for_c = 0

    #     for iter_res in all_iteration_results:
    #         if 'best_params' in iter_res and 'svc__C' in iter_res['best_params'] and 'test_accuracy' in iter_res:
    #             c_val = iter_res['best_params']['svc__C']
    #             test_acc = iter_res['test_accuracy']
    #             if c_val is not None and test_acc is not None and not np.isnan(test_acc):
    #                 c_value_performance[c_val].append(test_acc)
    #                 valid_results_for_c += 1

    #     if valid_results_for_c > 0 and len(c_value_performance) > 1:
    #         print("[INFO] Analyzing impact of 'C' parameter based on best performing models per iteration...")
    #         c_values_sorted = sorted(c_value_performance.keys())
    #         c_means = []
    #         c_stds = []
    #         c_counts = []

    #         print(f"{'C Value':<10} | {'Count':<5} | {'Mean Test Acc':<15} | {'Std Dev Test Acc':<15}")
    #         print(f"{'-'*10} | {'-'*5} | {'-'*15} | {'-'*15}")

    #         summary_c_data = []
    #         for c in c_values_sorted:
    #             accuracies = c_value_performance[c]
    #             mean_acc, std_acc = safe_mean_std(accuracies)
    #             count = len(accuracies)
    #             c_means.append(mean_acc)
    #             c_stds.append(std_acc)
    #             c_counts.append(count)
    #             print(f"{c:<10} | {count:<5} | {mean_acc:<15.4f} | {std_acc:<15.4f}")
    #             summary_c_data.append({'C_Value': c, 'Count': count, 'Mean_Test_Accuracy': mean_acc, 'Std_Dev_Test_Accuracy': std_acc})

    #         # Save C parameter analysis data
    #         try:
    #             df_c_summary = pd.DataFrame(summary_c_data)
    #             c_summary_path = os.path.join(VIS_PATH, "c_parameter_performance_summary.csv")
    #             df_c_summary.to_csv(c_summary_path, index=False)
    #             print(f"[INFO] C parameter performance summary saved to {c_summary_path}")
    #         except Exception as e:
    #             print(f"[ERROR] Could not save C parameter summary CSV: {e}")


    #         # --- Plotting C parameter impact ---
    #         try:
    #             plt.figure(figsize=(10, 6))
    #             plt.errorbar(c_values_sorted, c_means, yerr=c_stds, fmt='-o', capsize=5, marker='o', linestyle='-', markersize=8)
    #             plt.xscale('log') # Use log scale for C values
    #             plt.xlabel('SVM Regularization Parameter (C) - Log Scale')
    #             plt.ylabel('Mean Test Accuracy')
    #             plt.title('Impact of SVM Parameter C on Mean Test Accuracy (± Std Dev)')
    #             plt.grid(True, which="both", ls="--", alpha=0.6) # Grid for log scale
    #             plt.ylim(min(c_means) - max(c_stds)*1.5 if not np.isnan(min(c_means)) else 0.8 , 1.05) # Adjust y-limits dynamically
    #             # Add text annotation for counts
    #             for i, c in enumerate(c_values_sorted):
    #                 plt.text(c, c_means[i] + c_stds[i] * 0.5 , f'n={c_counts[i]}', ha='center', va='bottom', fontsize=9)

    #             c_plot_path = os.path.join(VIS_PATH, "c_parameter_impact_plot.png")
    #             plt.savefig(c_plot_path, dpi=300)
    #             plt.close()
    #             print(f"[INFO] C parameter impact plot saved to {c_plot_path}")
    #         except Exception as e:
    #             print(f"[ERROR] Could not generate or save C parameter plot: {e}")
    #             plt.close() # Ensure plot is closed even if error occurs

    #     elif len(c_value_performance) <= 1:
    #          print("[INFO] Skipping 'C' parameter analysis: Only one C value was selected across iterations.")
    #     else:
    #          print("[WARNING] No valid data found to analyze 'C' parameter impact.")


    # Average Confusion Matrix
    avg_conf_mat = np.zeros((n_classes_data, n_classes_data), dtype=float); valid_matrices = 0
    for res in all_iteration_results:
         if 'test_confusion_matrix' in res and isinstance(res['test_confusion_matrix'], list):
              cm = np.array(res['test_confusion_matrix']);
              # Check shape before adding
              if cm.shape == (n_classes_data, n_classes_data):
                  avg_conf_mat += cm; valid_matrices += 1
    if valid_matrices > 0: avg_conf_mat /= valid_matrices
    else: avg_conf_mat = None
    if avg_conf_mat is not None: print("\nAverage Confusion Matrix (TEST Set, Rounded):"); print(np.round(avg_conf_mat, 2))
    else: print("\n[WARNING] Could not calculate average confusion matrix.")

    # Generate final plots
    model_type_str = "SVM_Pipeline" # Define model type for plots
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
            'final_train_accuracy_mean': final_train_acc_mean, 'final_train_accuracy_std': final_train_acc_std,
            'avg_best_cv_score_mean': cv_score_mean, 'avg_best_cv_score_std': cv_score_std,
            'most_common_best_params': most_common_params,
            'best_iteration_num': best_iter_num,
            'best_iteration_test_accuracy': best_accuracy if best_iter_num != -1 else None,
        },
        'per_class_test_summary': per_class_summary_agg,
        'average_test_confusion_matrix': avg_conf_mat.tolist() if avg_conf_mat is not None else None,
    }

    # --- Save Final Summary ---
    final_summary_path = os.path.join(RESULTS_BASE_PATH, filenames_config['final_summary'])
    try:
        with open(final_summary_path, 'w') as f: json.dump(final_summary_data, f, indent=4, cls=NpEncoder)
        print(f"\n[INFO] Final results summary saved to {final_summary_path}")
    except Exception as e: print(f"[ERROR] Failed to save final summary: {e}")

    # ==============================================================================
    # FEATURE IMPORTANCE CALCULATION (Using BEST Iteration)
    # ==============================================================================
    # print("\n" + "="*30 + " FEATURE IMPORTANCE ANALYSIS (Using Best Iteration) " + "="*30)
    # if best_iter_num != -1:
    #     try:
    #         best_iter_path = os.path.join(RESULTS_BASE_PATH, f"iteration_{best_iter_num:02d}")
    #         model_load_path = os.path.join(best_iter_path, CONFIG['filenames']['final_model'])
    #         scaler_load_path = os.path.join(best_iter_path, CONFIG['filenames']['scaler']) # Scaler is needed if importance method requires original scale

    #         print(f"[INFO] Loading best SVM model from BEST iteration ({best_iter_num}): {model_load_path}")
    #         best_model_pipeline = joblib.load(model_load_path)

    #         # Call the SVM feature importance function
    #         compute_svm_feature_importance(
    #             model=best_model_pipeline, # Pass the whole pipeline or just the SVC step
    #             feature_names=feature_names,
    #             path_for_saving=RESULTS_BASE_PATH, # Base path, function creates iteration subfolder
    #             iteration_num=best_iter_num
    #         )

    #     except FileNotFoundError:
    #         print(f"[ERROR] Could not load model or scaler from BEST iteration ({best_iter_num}). Skipping feature importance.")
    #         print(f"  Expected model: {model_load_path}")
    #         print(f"  Expected scaler: {scaler_load_path}")
    #     except Exception as e:
    #         print(f"[ERROR] Failed during feature importance calculation: {e}")
    #         traceback.print_exc()
    # else:
    #     print("[INFO] Could not determine best iteration or no iterations were successful. Skipping feature importance analysis.")
    print("\n" + "="*30 + f" FEATURE IMPORTANCE ANALYSIS (Folds from Best Iteration: {best_iter_num}) " + "="*30)
    if best_iter_num != -1:
        try:
            # --- Reload data and config needed for the best iteration ---
            best_iter_path = os.path.join(RESULTS_BASE_PATH, f"iteration_{best_iter_num:02d}")
            scaler_load_path = os.path.join(best_iter_path, CONFIG['filenames']['scaler'])
            results_load_path = os.path.join(best_iter_path, CONFIG['filenames']['iteration_results'])

            print(f"[INFO] Loading scaler from BEST iteration ({best_iter_num}): {scaler_load_path}")
            scaler_best_iter = joblib.load(scaler_load_path)

            print(f"[INFO] Loading results from BEST iteration ({best_iter_num}) to get best params: {results_load_path}")
            with open(results_load_path, 'r') as f:
                best_iter_results_data = json.load(f)
            best_params_from_iter = best_iter_results_data.get('best_params')

            if not best_params_from_iter:
                print("[ERROR] Could not retrieve best_params from the best iteration's results file.")
                raise ValueError("Missing best_params in iteration results.")

            # --- Re-perform the exact same Train/Test split for the best iteration ---
            print("[INFO] Re-performing split for best iteration to get consistent training data...")
            X_train_best_iter, _, y_train_best_iter, _, sample_ids_train_best_iter, _ = \
                stratified_fixed_samples_per_class_split_train_test(
                    X_data, y_data, sample_ids_data,
                    test_samples_per_class=CONFIG['data_split']['test_samples_per_class'],
                    train_samples_per_class=CONFIG['data_split']['train_samples_per_class'],
                    random_state=best_iter_num * CONFIG.get('random_seed_base', 42) # Use same random state
                )

            # --- Scale the training data using the loaded scaler ---
            X_train_best_iter_scaled = scaler_best_iter.transform(X_train_best_iter)

            # --- Perform K-Fold on the best iteration's training data ---
            n_splits_kfold = CONFIG['svm_params'].get('cv_folds_gridsearch', 5) # Use same k as gridsearch
            # Using StratifiedKFold on the spectra - GroupKFold might be better if using sample_ids_train_best_iter
            # Let's use StratifiedKFold for now as it matches the paper's likely CV approach for epoch selection
            # If groups were critical *within* training, GroupKFold(n_splits=n_splits_kfold) and groups=sample_ids_train_best_iter would be used
            skf_feat_imp = StratifiedKFold(n_splits=n_splits_kfold, shuffle=True,
                                            random_state=best_iter_num * 11 + 42) # Use a different seed for fold split

            print(f"[INFO] Training on {n_splits_kfold} folds of best iteration's training data using best params: {best_params_from_iter}")
            fold_counter = 0
            for fold_train_idx, _ in skf_feat_imp.split(X_train_best_iter_scaled, y_train_best_iter): # We only need train indices for fitting
                fold_counter += 1
                print(f"  Processing Fold {fold_counter}/{n_splits_kfold} for feature importance...")

                X_fold_train = X_train_best_iter_scaled[fold_train_idx]
                y_fold_train = y_train_best_iter.iloc[fold_train_idx]

                # --- Create and Train SVM model for this fold with best parameters ---
                # Extract SVC specific params, removing the 'svc__' prefix
                svc_params = {k.split('__')[1]: v for k, v in best_params_from_iter.items() if k.startswith('svc__')}

                # Ensure necessary params are set, add probability if needed
                svc_params['random_state'] = CONFIG.get('random_seed_base', 42)
                svc_params['probability'] = True # Ensure probability estimates are enabled if needed later

                svm_fold_model = SVC(**svc_params)
                svm_fold_model.fit(X_fold_train, y_fold_train)

                # --- Compute and Save Feature Importance for this fold ---
                compute_svm_feature_importance(
                    model=svm_fold_model, # Pass the fitted SVC model directly
                    feature_names=feature_names,
                    path_for_saving=RESULTS_BASE_PATH,
                    iteration_num=best_iter_num,
                    fold_num=fold_counter # Pass the current fold number
                )
                del svm_fold_model; gc.collect() # Clean up model

        except FileNotFoundError:
            print(f"[ERROR] Could not load model/scaler/results from BEST iteration ({best_iter_num}). Skipping feature importance.")
            model_load_path = os.path.join(RESULTS_BASE_PATH, f"iteration_{best_iter_num:02d}", CONFIG['filenames']['final_model'])
            scaler_load_path = os.path.join(RESULTS_BASE_PATH, f"iteration_{best_iter_num:02d}", CONFIG['filenames']['scaler'])
            results_load_path = os.path.join(RESULTS_BASE_PATH, f"iteration_{best_iter_num:02d}", CONFIG['filenames']['iteration_results'])
            print(f"  Expected model: {model_load_path}")
            print(f"  Expected scaler: {scaler_load_path}")
            print(f"  Expected results: {results_load_path}")
        except Exception as e:
            print(f"[ERROR] Failed during feature importance calculation for folds: {e}")
            traceback.print_exc()
    else:
        print("[INFO] Could not determine best iteration or no iterations were successful. Skipping feature importance analysis.")


    # --- End ---
    script_end_time = time.time(); total_runtime = script_end_time - global_start_time
    print(f"\nTotal Script Runtime: {total_runtime:.2f} seconds ({(total_runtime)/60:.2f} minutes)")
    print(f"\nResults saved in: {RESULTS_BASE_PATH}")
    print("[INFO] Analysis complete.")
