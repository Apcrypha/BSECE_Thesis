import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
import joblib
import os

saveModel_directory = "Output Models"
saveGraph_directory = "Graphs"

# 1. Load separate Training and Testing CSV datasets
df_train = pd.read_csv("Dataset/PM2.5_Basic.csv").dropna()
df_test = pd.read_csv("Dataset/PM2.5_Meta.csv").dropna()
df_train.columns = df_train.columns.str.strip() #remove any leading/trailing whitespace from column names
df_test.columns = df_test.columns.str.strip()


# Define Features and Target (must match exact CSV column headers)
feature_cols_PM2_5 = ['Temperature', 'Humidity', 'PM10(KCl)', 'PM10(Smoke)', 'PM2.5(KCl)', 'PM2.5(Smoke)', 'PM1(KCl)', 'PM1(Smoke)'] 
target_col_PM2_5 = 'BAM_PM2.5'              

X_train = df_train[feature_cols_PM2_5]
y_train = df_train[target_col_PM2_5]

X_test = df_test[feature_cols_PM2_5]
y_test = df_test[target_col_PM2_5]

# 4. Initialize Random Forest with explicit hyperparameter control
rf_model = RandomForestRegressor(
    n_estimators        =   100,     # Total number of decision trees in the forest
    max_depth           =   4,         # Maximum depth limit for each tree (prevents overfitting)
    max_features        =   8,  # Features considered at each split ('sqrt', 'log2', or integer/float)
    min_samples_split   =   11,  # Minimum samples required to split an internal node
    min_samples_leaf    =   7,   # Minimum samples required to be at a leaf node
    random_state        =   89     # Seed for reproducible results
)

# 5. Train the model on the full training dataset
rf_model.fit(X_train, y_train)

joblib.dump(rf_model, os.path.join(saveModel_directory, 'PM2.5_Base_rf_model.joblib')) # Save the RF model to a file for future use

# 6. Predict on the separate test dataset
y_pred = rf_model.predict(X_test)

# 7. Evaluate model performance including MAE
mae = mean_absolute_error(y_test, y_pred)
rmse = root_mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("--- PM2.5 Base RF Model Evaluation Metrics ---")
print(f"R² Score                      : {r2:.4f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.4f}")
print(f"Mean Absolute Error (MAE) : {mae:.4f}")


# 8. Create side-by-side plot layout
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
ax1.scatter(y_test, y_pred, alpha=0.7, color='#0EA5E9', edgecolors='#0369A1', label='Validation Samples')

# Add 1:1 Ideal Line (Where predictions perfectly match reference)
min_val = min(y_test.min(), y_pred.min())
max_val = max(y_test.max(), y_pred.max())
ax1.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='1:1 Ideal Line')

ax1.set_title('PM2.5 Base Random Forest', fontsize=12, fontweight='bold')
ax1.set_xlabel('Reference BAM PM2.5(µg/m³)', fontsize=11)
ax1.set_ylabel('RFR Predicted PM2.5 (µg/m³)', fontsize=11)
ax1.legend(loc='upper left')
ax1.grid(True, linestyle='--', alpha=0.5)

# Metrics Box Overlay
metrics_text = f"$R^2$ = {r2:.3f}\nRMSE = {rmse:.2f} µg/m³\nMAE = {mae:.2f} µg/m³"
ax1.text(0.60, 0.08, metrics_text, transform=ax1.transAxes, fontsize=11,
         bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.9, edgecolor='#CBD5E1'))

# Convert to numpy arrays or plot a subset (e.g., first 100 samples) for visual clarity
samples_to_plot = 100 
sample_index = np.arange(1, min(len(y_test), samples_to_plot) + 1)

ax2.plot(sample_index, np.array(y_test)[:samples_to_plot], label='Actual (Reference)', color='#1E293B', linewidth=2, marker='o', markersize=3)
ax2.plot(sample_index, np.array(y_pred)[:samples_to_plot], label='Model Prediction', color='#F97316', linestyle='--', linewidth=2, marker='x', markersize=3)

ax2.set_title(f'PM2.5 Base Random Forest Time-Series Validation (First {samples_to_plot} Samples)', fontsize=12, fontweight='bold')
ax2.set_xlabel('Sequence / Time Index', fontsize=11)
ax2.set_ylabel('PM2.5 Concentration (µg/m³)', fontsize=11)
ax2.legend(loc='upper right')
ax2.grid(True, linestyle='--', alpha=0.5)

# Adjust layout and display / save graph
plt.tight_layout()
plt.savefig(os.path.join(saveGraph_directory, 'PM2.5_RFR_Validation_Results.png'), dpi=300)
plt.show()