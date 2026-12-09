# This code outputs a 3x3 grid of scatter plots comparing the predictions of 5 pre-trained base learners against the reference BAM values,
# along with the raw sensor readings (KCl and Smoke) for comparison.
# It also computes and displays evaluation metrics (R², RMSE, MAE) for each model and the raw readings.

import os
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

# Output directory setup
saveGraph_directory = "Graphs"
os.makedirs(saveGraph_directory, exist_ok=True)

# 1. Import / Load the 5 pre-trained base models and scaler from disk
Base_rf_model = joblib.load("Output Models/PM2.5_Base_rf_model.joblib")
Base_mlr_model = joblib.load("Output Models/PM2.5_Base_mlr_model.joblib")
Base_svr_rbf_model = joblib.load("Output Models/PM2.5_Base_svr_rbf_model.joblib")
Base_svr_linear_model = joblib.load("Output Models/PM2.5_Base_svr_linear_model.joblib")
Base_svr_poly_model = joblib.load("Output Models/PM2.5_Base_svr_poly_model.joblib")
scaler_X = joblib.load("Output Models/PM2.5_Base_svr_rbf_scaler_model.joblib")  # SVR models share the same scaler

# 2. Load Validation CSV dataset and strip column header whitespace
df_test = pd.read_csv("Dataset/PM2.5_Validation.csv")
df_test.columns = df_test.columns.str.strip()

# 3. Define Features and Target (must match exact CSV column headers)
feature_cols_PM2_5 = [
    "Temperature",
    "Humidity",
    "PM10(KCl)",
    "PM10(Smoke)",
    "PM2.5(KCl)",
    "PM2.5(Smoke)",
    "PM1(KCl)",
    "PM1(Smoke)",
]
target_col_PM2_5 = "BAM_PM2.5"

# Drop rows with missing values in the active feature/target columns
df_test = df_test.dropna(subset=feature_cols_PM2_5 + [target_col_PM2_5])

# Extract only the 8 input features (in exact training order) and the target
X_test = df_test[feature_cols_PM2_5]
y_test = df_test[target_col_PM2_5]
X_test_scaled = scaler_X.transform(X_test)

# 4. Generate Predictions for all 5 Base Learners
predictions = {
    "Base Random Forest": Base_rf_model.predict(X_test),
    "Base MLR": Base_mlr_model.predict(X_test),
    "Base SVR (RBF)": Base_svr_rbf_model.predict(X_test_scaled),
    "Base SVR (Linear)": Base_svr_linear_model.predict(X_test_scaled),
    "Base SVR (Polynomial)": Base_svr_poly_model.predict(X_test_scaled),
}

# Pre-ML raw sensor readings
raw_kcl = df_test["PM2.5(KCl)"]
raw_smoke = df_test["PM2.5(Smoke)"]


# 5. Compute Evaluation Metrics (R², RMSE, MAE)
def get_metrics(y_true, y_pred):
    return {
        "r2": r2_score(y_true, y_pred),
        "rmse": root_mean_squared_error(y_true, y_pred),
        "mae": mean_absolute_error(y_true, y_pred),
    }


print("=== PM2.5 BASE LEARNERS & PRE-ML EVALUATION METRICS ===")
for name, y_pred in predictions.items():
    m = get_metrics(y_test, y_pred)
    print(f"{name:<22} | R² = {m['r2']:7.4f} | RMSE = {m['rmse']:7.2f} µg/m³ | MAE = {m['mae']:7.2f} µg/m³")

m_kcl = get_metrics(y_test, raw_kcl)
m_smoke = get_metrics(y_test, raw_smoke)
print("-" * 78)
print(f"{'Pre-ML PM2.5(KCl)':<22} | R² = {m_kcl['r2']:7.4f} | RMSE = {m_kcl['rmse']:7.2f} µg/m³ | MAE = {m_kcl['mae']:7.2f} µg/m³")
print(f"{'Pre-ML PM2.5(Smoke)':<22} | R² = {m_smoke['r2']:7.4f} | RMSE = {m_smoke['rmse']:7.2f} µg/m³ | MAE = {m_smoke['mae']:7.2f} µg/m³")

# 6. Plot 3x3 Scatter Plot Grid (5 Base Learners + 6th Pre-ML Comparison Graph)
fig, axes = plt.subplots(3, 2, figsize=(18, 16))
axes_flat = axes.flatten()

model_styles = [
    ("Base Random Forest", "#059669", "#047857"),
    ("Base MLR", "#8B5CF6", "#6D28D9"),
    ("Base SVR (RBF)", "#0D9488", "#0F766E"),
    ("Base SVR (Linear)", "#0EA5E9", "#0284C7"),
    ("Base SVR (Polynomial)", "#EC4899", "#BE185D"),
]

# Plots 1 to 5: Base Learner Scatter Plots
for idx, (model_name, face_color, edge_color) in enumerate(model_styles):
    ax = axes_flat[idx]
    y_pred = predictions[model_name]
    m = get_metrics(y_test, y_pred)

    ax.scatter(
        y_test,
        y_pred,
        alpha=0.7,
        color=face_color,
        edgecolors=edge_color,
        label="Predicted Samples",
    )

    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    ax.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=2, label="1:1 Ideal Line")

    ax.set_title(model_name, fontsize=12, fontweight="bold")
    ax.set_xlabel("Reference BAM PM2.5 (µg/m³)", fontsize=10)
    ax.set_ylabel("Predicted PM2.5 (µg/m³)", fontsize=10)
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(True, linestyle="--", alpha=0.5)

    metrics_text = (
        f"$R^2$ = {m['r2']:.3f}\n"
        f"RMSE = {m['rmse']:.2f} µg/m³\n"
        f"MAE = {m['mae']:.2f} µg/m³"
    )
    ax.text(
        0.56,
        0.07,
        metrics_text,
        transform=ax.transAxes,
        fontsize=9.5,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="white", alpha=0.92, edgecolor="#CBD5E1"),
    )

# Plot 6: Pre-ML Raw Sensor Readings (Both PM2.5 KCl and PM2.5 Smoke)
ax6 = axes_flat[5]
ax6.scatter(
    y_test,
    raw_kcl,
    alpha=0.65,
    color="#2563EB",
    edgecolors="#1D4ED8",
    marker="o",
    label="Raw PM2.5 (KCl)",
)
ax6.scatter(
    y_test,
    raw_smoke,
    alpha=0.65,
    color="#F97316",
    edgecolors="#C2410C",
    marker="^",
    label="Raw PM2.5 (Smoke)",
)

min_raw = min(y_test.min(), raw_kcl.min(), raw_smoke.min())
max_raw = max(y_test.max(), raw_kcl.max(), raw_smoke.max())
ax6.plot([min_raw, max_raw], [min_raw, max_raw], "r--", linewidth=2, label="1:1 Ideal Line")

ax6.set_title("Pre-ML Readings: PM2.5 (KCl & Smoke)", fontsize=12, fontweight="bold")
ax6.set_xlabel("Reference BAM PM2.5 (µg/m³)", fontsize=10)
ax6.set_ylabel("Raw Sensor PM2.5 (µg/m³)", fontsize=10)
ax6.legend(loc="upper left", fontsize=8.5)
ax6.grid(True, linestyle="--", alpha=0.5)

pre_ml_text = (
    f"PM2.5 (KCl):\n"
    f"  $R^2$={m_kcl['r2']:.3f} | RMSE={m_kcl['rmse']:.2f} | MAE={m_kcl['mae']:.2f}\n"
    f"PM2.5 (Smoke):\n"
    f"  $R^2$={m_smoke['r2']:.3f} | RMSE={m_smoke['rmse']:.2f} | MAE={m_smoke['mae']:.2f}"
)
ax6.text(
    0.34,
    0.05,
    pre_ml_text,
    transform=ax6.transAxes,
    fontsize=8.5,
    bbox=dict(boxstyle="round,pad=0.45", facecolor="white", alpha=0.92, edgecolor="#CBD5E1"),
)

plt.suptitle("PM2.5 Base Learners vs. Pre-ML Sensor Readings (Validation Set)", fontsize=15, fontweight="bold", y=0.995)
plt.tight_layout()
plt.savefig(os.path.join(saveGraph_directory, "PM2.5_Base_Learners_vs_Pre-ML.png"), dpi=300, bbox_inches="tight")
plt.show()