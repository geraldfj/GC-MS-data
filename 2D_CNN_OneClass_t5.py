import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, KFold
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score,confusion_matrix 
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, LSTM, Conv1D, MaxPooling1D, Flatten, Dense, Dropout, Conv2D
import json
import shutil
from pathlib import Path
from tensorflow import keras
from tensorflow.keras import layers, models
import joblib


#n_oils = 1500
#oils_data_dir = "/home/gzj0002/AI_Forensics/OneClass/OilsData/"+str(n_oils)+"/DH/"
#res_dh_folder = "/home/gzj0002/AI_Forensics/OneClass/Residues/DH/"
#res_nondh_folder = "/home/gzj0002/AI_Forensics/OneClass/Residues/NonDH/"

n_oils = 250
oils_data_dir = "C:\\Users\\gzj0002\\Box\\Research\\AI_Forensics\\OneClass\\Data\\"+str(n_oils)+"\\DH\\"
res_dh_folder = "C:\\Users\\gzj0002\\Box\\Research\\AI_Forensics\\NeuralNetworks\\Residues\\DH\\"
res_nondh_folder = "C:\\Users\\gzj0002\\Box\\Research\\AI_Forensics\\NeuralNetworks\\Residues\\NonDH\\"

ions = 'three_ions' #'191','217','218','two_ions','three_ions'

# Create a directory to store results
os.makedirs("results_"+str(n_oils)+"_"+str(ions)+"_json", exist_ok=True)
results_dir = Path(f"results_{n_oils}_{ions}_json")

# Build 2D CNN Autoencoder for One-Class Classification
def build_autoencoder(input_shape):
    """
    Build a 2D CNN Autoencoder for anomaly detection.
    The model learns to reconstruct normal samples.
    Anomalies will have higher reconstruction error.
    """
    # Encoder
    inputs = layers.Input(shape=input_shape)
    
    # Encoder layers
    x = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(inputs)
    x = layers.MaxPooling2D((2, 2), padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.2)(x)
    
    x = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(x)
    x = layers.MaxPooling2D((2, 2), padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.2)(x)
    
    x = layers.Conv2D(256, (3, 3), activation='relu', padding='same')(x)
    x = layers.MaxPooling2D((2, 2), padding='same')(x)
    x = layers.BatchNormalization()(x)
    
    # Bottleneck
    x = layers.Conv2D(512,(3,3),activation='relu',padding='same')(x)
    encoded = layers.BatchNormalization()(x)
    
    # Decoder layers
    x = layers.Conv2D(256, (3, 3), activation='relu', padding='same')(encoded)
    x = layers.UpSampling2D((2, 2))(x)
    x = layers.BatchNormalization()(x)
    
    x = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(x)
    x = layers.UpSampling2D((2, 2))(x)
    x = layers.BatchNormalization()(x)
    
    x = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(x)
    x = layers.UpSampling2D((2, 2))(x)
    
    # Output layer - reconstruct to original dimensions
    decoded = layers.Conv2D(1, (3, 3), activation='sigmoid', padding='same')(x)
    
    # Crop to exact input dimensions
    target_h, target_w = input_shape[0], input_shape[1]
    
    # Use Lambda layer to ensure exact dimensions
    decoded = layers.Lambda(
        lambda x: x[:, :target_h, :target_w, :],
        output_shape=(target_h, target_w, 1)
    )(decoded)
    
    autoencoder = models.Model(inputs, decoded)
    return autoencoder

def _to_py(obj):
    """Convert numpy types to plain Python for JSON."""
    if isinstance(obj, (np.floating, np.float32, np.float64)):
        return float(obj)
    if isinstance(obj, (np.integer, np.int32, np.int64)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def oneclass_cv_normal_acceptance_json(
    X_train_scaled_4d,      # (n, H, W, 1) normals only
    build_fn,
    n_splits=5,
    random_state=42,
    epochs=80,
    batch_size=32,
    threshold_percentile=95
):
    """
    One-class CV metric: normal acceptance rate on held-out folds (1 - FPR).
    For each fold:
      - train on normal-only train fold
      - threshold from train-fold reconstruction errors
      - score on held-out fold: fraction predicted normal
    """
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    fold_scores = []

    for _, (tr_idx, va_idx) in enumerate(kf.split(X_train_scaled_4d), start=1):
        X_tr = X_train_scaled_4d[tr_idx]
        X_va = X_train_scaled_4d[va_idx]

        model = build_fn(X_tr.shape[1:])
        model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.0001), loss="mse")

        model.fit(
            X_tr, X_tr,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=0.15,
            callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)],
            verbose=0
        )

        # Train errors -> threshold
        X_tr_pred = model.predict(X_tr, verbose=0)
        tr_err = np.mean(np.abs(X_tr - X_tr_pred), axis=(1, 2, 3))
        thr = np.percentile(tr_err, threshold_percentile)

        # Val errors -> anomalies
        X_va_pred = model.predict(X_va, verbose=0)
        va_err = np.mean(np.abs(X_va - X_va_pred), axis=(1, 2, 3))
        va_is_anom = va_err > thr

        # val is all normal => correct when predicted normal
        normal_acceptance = float(np.mean(~va_is_anom))
        fold_scores.append(normal_acceptance)

        # avoid graph buildup across folds
        tf.keras.backend.clear_session()

    fold_scores = np.array(fold_scores, dtype=float)
    return {
        "metric": "normal_acceptance_rate",
        "n_splits": int(n_splits),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "threshold_percentile": float(threshold_percentile),
        "fold_scores": fold_scores.tolist(),
        "mean": float(fold_scores.mean()),
        "std": float(fold_scores.std())
    }











# Map ions option -> columns to keep
ion_cols_map = {
    '191': ['m/z=191'],
    '217': ['m/z=217'],
    '218': ['m/z=218'],
    'two_ions': ['m/z=191', 'm/z=217'],
    'three_ions': ['m/z=191', 'm/z=217', 'm/z=218']
}

if ions not in ion_cols_map:
    raise ValueError(f"Invalid ions='{ions}'. Choose from {list(ion_cols_map.keys())}")

selected_cols = ion_cols_map[ions]

# DH oils
X_oils = []
for oil_file_name in os.listdir(oils_data_dir):
    if oil_file_name.endswith('.csv'):
        oil_file_path = os.path.join(oils_data_dir, oil_file_name)

        df = pd.read_csv(oil_file_path)  # uses the header row in the file

        # (Optional safety) ensure required columns exist
        missing = [c for c in selected_cols if c not in df.columns]
        if missing:
            raise KeyError(f"{oil_file_name} is missing columns: {missing}. Found: {list(df.columns)}")

        oil_data = df[selected_cols].to_numpy()
        X_oils.append(oil_data)

# Convert to numpy arrays
X_oils = np.array(X_oils)
print(f"Oil data shape: {X_oils.shape}")

# Split into train and test sets
X_train, X_test = train_test_split(X_oils, test_size=0.2, random_state=42)
print(f"Training set shape: {X_train.shape}")
print(f"Test set shape: {X_test.shape}")


# Normalize the data using RobustScaler
print("\nNormalizing data...")
# Reshape for scaling (flatten samples)
n_train_samples = X_train.shape[0]
n_test_samples = X_test.shape[0]
n_timesteps = X_train.shape[1]
n_channels = X_train.shape[2]

# Flattening the data for 
X_train_reshaped = X_train.reshape(-1, n_channels)
X_test_reshaped = X_test.reshape(-1, n_channels)

print(f"Flattened training data shape: {X_train_reshaped.shape}")
print(f"Flattened test data shape: {X_train_reshaped.shape}")

# Fit scaler on training data only
scaler = RobustScaler()
X_train_scaled = scaler.fit_transform(X_train_reshaped)
X_test_scaled = scaler.transform(X_test_reshaped)

# Reshape back to original dimensions
X_train_scaled = X_train_scaled.reshape(n_train_samples, n_timesteps, n_channels)
X_test_scaled = X_test_scaled.reshape(n_test_samples, n_timesteps, n_channels)

print(f"Scaled training data shape: {X_train_scaled.shape}")
print(f"Scaled test data shape: {X_test_scaled.shape}")
print(f"Scaled data range: [{X_train_scaled.min():.4f}, {X_train_scaled.max():.4f}]")


# Save the scaler for later use
scaler_filename = 'robust_scaler_'+str(ions)+'_'+str(n_oils)+'.pkl'
joblib.dump(scaler, scaler_filename)
print(f"\nScaler saved to '{scaler_filename}'")

# Expand dimensions for 2D CNN (add channel dimension)
# Shape: (samples, height, width, channels) for Conv2D
X_train_scaled = np.expand_dims(X_train_scaled, axis=-1)
X_test_scaled = np.expand_dims(X_test_scaled, axis=-1)

print(f"\nFinal input shape for CNN: {X_train_scaled.shape}")

# Create model
input_shape = (X_train_scaled.shape[1], X_train_scaled.shape[2], X_train_scaled.shape[3])
autoencoder = build_autoencoder(input_shape)

# Compile the model
autoencoder.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.0001),
    loss='mse',
    metrics=['mae']
)

print(autoencoder.summary())

# Train the model
print("\nTraining the model...")
history = autoencoder.fit(
    X_train_scaled, X_train_scaled,
    epochs=500,
    batch_size=32,
    validation_split=0.15,
    callbacks=[
        keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=15,
            restore_best_weights=True
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=7,
            min_lr=1e-7
        )
    ],
    verbose=0
)
# Save the trained model
model_filename = 'anomaly_detection_model_'+str(ions)+'_'+str(n_oils)+'.h5'
autoencoder.save(model_filename)
print(f"\nModel saved to '{model_filename}'")

# Cross-validation (one-class) on training normals
# ----------------------------
cv_result = oneclass_cv_normal_acceptance_json(
    X_train_scaled,
    build_fn=build_autoencoder,
    n_splits=5,
    epochs=50,                 # reduce if too slow
    batch_size=32,
    threshold_percentile=95
)

with open(results_dir / "cv_training_oneclass.json", "w") as f:
    json.dump(cv_result, f, indent=2)



# Calculate reconstruction errors
print("\nCalculating reconstruction errors...")
X_train_pred = autoencoder.predict(X_train_scaled, verbose=0)
train_reconstruction_errors = np.mean(np.abs(X_train_scaled - X_train_pred), axis=(1, 2, 3))

X_test_pred = autoencoder.predict(X_test_scaled, verbose=0)
test_reconstruction_errors = np.mean(np.abs(X_test_scaled - X_test_pred), axis=(1, 2, 3))

print(f"Training reconstruction error - Mean: {np.mean(train_reconstruction_errors):.6f}, Std: {np.std(train_reconstruction_errors):.6f}")
print(f"Test reconstruction error - Mean: {np.mean(test_reconstruction_errors):.6f}, Std: {np.std(test_reconstruction_errors):.6f}")


# DH Residues
X_dh_residues = []
for res_dh_file_name in os.listdir(res_dh_folder):
    if res_dh_file_name.endswith('.csv'):
        res_dh_file_path = os.path.join(res_dh_folder,res_dh_file_name)
        df_dh_residues = pd.read_csv(res_dh_file_path)
        
        # Ensure required columns exist
        missing = [c for c in selected_cols if c not in df_dh_residues.columns]
        if missing:
            raise KeyError(f"{res_dh_file_name} is missing columns: {missing}. Found: {list(df_dh_residues.columns)}")        
        
        
        res_dh_data = df_dh_residues[selected_cols].to_numpy()
        X_dh_residues.append(res_dh_data)

# Convert to numpy arrays
X_dh_residues = np.array(X_dh_residues)
print(f"DH residues data shape: {X_dh_residues.shape}")

# Reshape for scaling (flatten samples)
n_res_dh_samples = X_dh_residues.shape[0]

# Scaling
X_dh_residues_reshaped = X_dh_residues.reshape(-1, n_channels)
print(f"Flattened DH residues data shape: {X_dh_residues_reshaped.shape}")

X_dh_residues_scaled = scaler.transform(X_dh_residues_reshaped)

# Reshape back to original dimensions
X_dh_residues_scaled = X_dh_residues_scaled.reshape(n_res_dh_samples, n_timesteps, n_channels)

print(f"Scaled DH residues data shape: {X_dh_residues_scaled.shape}")

# Expand dimensions for 2D CNN (add channel dimension)
# Shape: (samples, height, width, channels) for Conv2D
X_dh_residues_scaled = np.expand_dims(X_dh_residues_scaled, axis=-1)
print(f"\nFinal input shape of DH residues for CNN: {X_dh_residues_scaled.shape}")

# Make predictions
X_dh_residues_pred = autoencoder.predict(X_dh_residues_scaled, verbose=0)
dh_residues_reconstruction_errors = np.mean(np.abs(X_dh_residues_scaled-X_dh_residues_pred),axis=(1,2,3))
print(f"DH residues reconstruction error - Mean: {np.mean(dh_residues_reconstruction_errors):.6f}, Std: {np.std(dh_residues_reconstruction_errors):.6f}")



# Non DH residues oils
X_nondh_residues = []
for res_nondh_file_name in os.listdir(res_nondh_folder):
    if res_nondh_file_name.endswith('.csv'):
        res_nondh_file_path = os.path.join(res_nondh_folder,res_nondh_file_name)
        
        df_nondh_residues = pd.read_csv(res_nondh_file_path)
        
        # Ensure required columns exist
        missing = [c for c in selected_cols if c not in df_nondh_residues.columns]
        if missing:
            raise KeyError(f"{res_nondh_file_name} is missing columns: {missing}. Found: {list(df_nondh_residues.columns)}")        
        
        res_nondh_data = df_nondh_residues[selected_cols].to_numpy()
        X_nondh_residues.append(res_nondh_data)

# Convert to numpy arrays
X_nondh_residues = np.array(X_nondh_residues)
print(f"NonDH residues data shape: {X_nondh_residues.shape}")

# Reshape for scaling (flatten samples)
n_res_nondh_samples = X_nondh_residues.shape[0]

# Scaling
X_nondh_residues_reshaped = X_nondh_residues.reshape(-1, n_channels)
print(f"Flattened NonDH residues data shape: {X_nondh_residues_reshaped.shape}")

X_nondh_residues_scaled = scaler.transform(X_nondh_residues_reshaped)

# Reshape back to original dimensions
X_nondh_residues_scaled = X_nondh_residues_scaled.reshape(n_res_nondh_samples, n_timesteps, n_channels)

print(f"Scaled NonDH residues data shape: {X_nondh_residues_scaled.shape}")

# Expand dimensions for 2D CNN (add channel dimension)
# Shape: (samples, height, width, channels) for Conv2D
X_nondh_residues_scaled = np.expand_dims(X_nondh_residues_scaled, axis=-1)
print(f"\nFinal input shape of NonDH residues for CNN: {X_nondh_residues_scaled.shape}")

# Make predictions
X_nondh_residues_pred = autoencoder.predict(X_nondh_residues_scaled, verbose=0)
nondh_residues_reconstruction_errors = np.mean(np.abs(X_nondh_residues_scaled-X_nondh_residues_pred),axis=(1,2,3))
print(f"NonDH residues reconstruction error - Mean: {np.mean(nondh_residues_reconstruction_errors):.6f}, Std: {np.std(nondh_residues_reconstruction_errors):.6f}")


# Search for best threshold
thresholds = np.linspace(
    np.percentile(train_reconstruction_errors, 80),
    np.percentile(train_reconstruction_errors, 99),
    100
)

best_threshold = None
best_accuracy = 0
best_result = None

print("\nSearching for optimal threshold...")

for thresh in thresholds:
    
    
    
    # DH predictions (should be Normal = False)
    dh_pred = dh_residues_reconstruction_errors > thresh
    
    # NonDH predictions (should be Anomaly = True)
    nondh_pred = nondh_residues_reconstruction_errors > thresh
    
    # Calculate accuracy
    dh_correct = np.sum(~dh_pred)  # Should be Normal (False)
    nondh_correct = np.sum(nondh_pred)  # Should be Anomaly (True)
    
    total_correct = dh_correct + nondh_correct
    total_samples = len(dh_residues_reconstruction_errors) + len(nondh_residues_reconstruction_errors)
    accuracy = total_correct / total_samples * 100
    
    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_threshold = thresh
        best_result = {
            'threshold': thresh,
            'accuracy': accuracy,
            'dh_normal_pct': np.sum(~dh_pred) / len(dh_pred) * 100,
            'dh_anomaly_pct': np.sum(dh_pred) / len(dh_pred) * 100,
            'nondh_normal_pct': np.sum(~nondh_pred) / len(nondh_pred) * 100,
            'nondh_anomaly_pct': np.sum(nondh_pred) / len(nondh_pred) * 100
        }

print("OPTIMAL THRESHOLD FOUND")
print(f"Threshold: {best_threshold:.6f}")
print(f"Overall Accuracy: {best_accuracy:.1f}%")
print(f"\nDH (Normal) - Normal: {best_result['dh_normal_pct']:.1f}%, Anomaly: {best_result['dh_anomaly_pct']:.1f}%")
print(f"NonDH (Anomaly) - Normal: {best_result['nondh_normal_pct']:.1f}%, Anomaly: {best_result['nondh_anomaly_pct']:.1f}%")

# Use the optimum threshold
optimum_threshold = best_threshold





# DH Residues predictions
dh_residues_anomaly_predictions = dh_residues_reconstruction_errors > optimum_threshold

print("\nDH residues Prediction results:")
dh_residues_normal_count = np.sum(~dh_residues_anomaly_predictions)
dh_residues_anomaly_count = np.sum(dh_residues_anomaly_predictions)
dh_total = len(dh_residues_anomaly_predictions)

print(f"Normal: {dh_residues_normal_count}/{dh_total} ({dh_residues_normal_count/dh_total*100:.1f}%)")
print(f"Anomaly: {dh_residues_anomaly_count}/{dh_total} ({dh_residues_anomaly_count/dh_total*100:.1f}%)")

# NonDH Residues predictions
nondh_residues_anomaly_predictions = nondh_residues_reconstruction_errors > optimum_threshold

print("\nNonDH residues Prediction results:")
nondh_residues_normal_count = np.sum(~nondh_residues_anomaly_predictions)
nondh_residues_anomaly_count = np.sum(nondh_residues_anomaly_predictions)
nondh_total = len(nondh_residues_anomaly_predictions)

print(f"Normal: {nondh_residues_normal_count}/{nondh_total} ({nondh_residues_normal_count/nondh_total*100:.1f}%)")
print(f"Anomaly: {nondh_residues_anomaly_count}/{nondh_total} ({nondh_residues_anomaly_count/nondh_total*100:.1f}%)")

# Save threshold information
threshold_info = {
    'threshold': optimum_threshold,
    'train_mean': np.mean(train_reconstruction_errors),
    'train_std': np.std(train_reconstruction_errors),
    'best_accuracy': best_accuracy
}
threshold_filename = 'anomaly_threshold_'+str(ions)+'_'+str(n_oils)+'.pkl'
joblib.dump(threshold_info, threshold_filename, protocol=4)

print("\nCreating prediction table...")
results = []

# Get file names in same order as loaded earlier
dh_files = [f for f in os.listdir(res_dh_folder) if f.endswith('.csv')]
nondh_files = [f for f in os.listdir(res_nondh_folder) if f.endswith('.csv')]

# DH files
for fname, pred in zip(dh_files, dh_residues_anomaly_predictions):
    
    predicted_label = "NonDH" if pred else "DH"
    
    results.append({
        "File": fname,
        "Actual": "DH",
        "Predicted": predicted_label
    })


# NonDH files
for fname, pred in zip(nondh_files, nondh_residues_anomaly_predictions):
    
    predicted_label = "NonDH" if pred else "DH"
    
    results.append({
        "File": fname,
        "Actual": "NonDH",
        "Predicted": predicted_label
    })


# Convert to dataframe
results_df = pd.DataFrame(results)

# Save CSV
output_csv = f"Residue_Predictions_{ions}_{n_oils}.csv"
results_df.to_csv(output_csv, index=False)

# ================================
# Save metrics + move CSV to results folder
# ================================

# ---- Test set metrics (DH oils only) ----
# NOTE: y_test_true contains only normal class (0). Precision/recall/F1 for class 1 are not defined.
X_test_is_anom = (test_reconstruction_errors > optimum_threshold).astype(int)
y_test_true = np.zeros(len(X_test_is_anom), dtype=int)

test_accuracy = float(accuracy_score(y_test_true, X_test_is_anom))
test_false_positive_rate = float(np.mean(X_test_is_anom == 1))
test_confusion = confusion_matrix(y_test_true, X_test_is_anom).tolist()

test_metrics = {
    "set": "test_DH_oils_only",
    "threshold_used": float(optimum_threshold),
    "accuracy_normal_acceptance": test_accuracy,
    "false_positive_rate": test_false_positive_rate,
    "precision": None,
    "recall": None,
    "f1": None,
    "confusion_matrix": test_confusion
}

with open(results_dir / "metrics_test.json", "w") as f:
    json.dump(test_metrics, f, indent=2)

# ---- Residues metrics (DH=0 vs NonDH=1) ----
y_res_true = np.concatenate([
    np.zeros(len(dh_residues_anomaly_predictions), dtype=int),
    np.ones(len(nondh_residues_anomaly_predictions), dtype=int)
])

y_res_pred = np.concatenate([
    dh_residues_anomaly_predictions.astype(int),
    nondh_residues_anomaly_predictions.astype(int)
])

res_metrics = {
    "set": "residues_DH_vs_NonDH",
    "threshold_used": float(optimum_threshold),
    "accuracy": float(accuracy_score(y_res_true, y_res_pred)),
    "precision": float(precision_score(y_res_true, y_res_pred, zero_division=0)),
    "recall": float(recall_score(y_res_true, y_res_pred, zero_division=0)),
    "f1": float(f1_score(y_res_true, y_res_pred, zero_division=0)),
    "confusion_matrix": confusion_matrix(y_res_true, y_res_pred).tolist(),
    "n_dh": int(len(dh_residues_anomaly_predictions)),
    "n_nondh": int(len(nondh_residues_anomaly_predictions))
}

with open(results_dir / "metrics_residues.json", "w") as f:
    json.dump(res_metrics, f, indent=2)

# ---- Per-group rates (helpful diagnostic) ----
per_group = {
    "dh_true_normal_rate": float(np.mean(~dh_residues_anomaly_predictions)),
    "dh_false_anomaly_rate": float(np.mean(dh_residues_anomaly_predictions)),
    "nondh_true_anomaly_rate": float(np.mean(nondh_residues_anomaly_predictions)),
    "nondh_false_normal_rate": float(np.mean(~nondh_residues_anomaly_predictions))
}

with open(results_dir / "metrics_residues_per_group.json", "w") as f:
    json.dump(per_group, f, indent=2)

# ---- Save a master summary JSON ----
summary = {
    "n_oils": int(n_oils),
    "ions": str(ions),
    "scaler_file": scaler_filename,
    "model_file": model_filename,
    "threshold_file": threshold_filename,
    "best_threshold_search_accuracy_pct": float(best_accuracy),
    "optimum_threshold": float(optimum_threshold),
    "cv_training_oneclass_file": "cv_training_oneclass.json",
    "metrics_test_file": "metrics_test.json",
    "metrics_residues_file": "metrics_residues.json",
    "metrics_residues_per_group_file": "metrics_residues_per_group.json",
    "predictions_csv": f"Residue_Predictions_{ions}_{n_oils}.csv"
}

with open(results_dir / "summary.json", "w") as f:
    json.dump(summary, f, indent=2)

# ---- Move the predictions CSV into the results folder ----
pred_csv_src = Path(output_csv)
pred_csv_dst = results_dir / pred_csv_src.name

# If you prefer copy instead of move, replace shutil.move with shutil.copy2
shutil.move(str(pred_csv_src), str(pred_csv_dst))



