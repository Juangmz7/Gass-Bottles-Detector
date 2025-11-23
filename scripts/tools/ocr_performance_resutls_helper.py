import pandas as pd
import numpy as np
from sklearn.metrics import precision_score, recall_score, fbeta_score, mean_absolute_error, mean_squared_error

# ==========================================
#               CONFIGURATION
# ==========================================

# --- File Paths ---
prediction_file = 'Mtrain_2025-11-23_17h22m.csv'
GROUND_TRUTH_PATH = '../output_data/ground_truth/ground_truth.csv'
PREDICTIONS_PATH = f'/output_data/{prediction_file}'
# PREDICTIONS_PATH = f'../output_data/{prediction_file}'
OUTPUT_EXCEL_PATH = '../output_data/performance/performance.xlsx'

# --- Column Names (Based on your snippet) ---
COL_ID = 'ObjectID'           # Matches "Global_ID_X"
COL_WEIGHT = 'Tarra_Weight'   # Matches "15.9", "10.7" etc.

# --- Classification Columns (Not in your snippet, ensure these exist!) ---
# You need a column that says "fill" or "push" to calculate Precision/Recall
COL_CLASS = 'Status'          # Change this if your column is named differently (e.g., 'Class', 'Type')

# --- Metric Parameters ---
POSITIVE_LABEL = 'fill'       # Class to detect
DANGEROUS_THRESHOLD = 500     # Grams
BETA_FACTOR = 2.0             # F2 Score beta

# ==========================================
#               MAIN LOGIC
# ==========================================

def calculate_performance():
    print("Loading data...")
    try:
        # Load CSVs
        df_true = pd.read_csv(GROUND_TRUTH_PATH)
        df_pred = pd.read_csv(PREDICTIONS_PATH)
        
        # --- Data Cleaning: Convert Weight Strings to Floats ---
        for df in [df_true, df_pred]:
            if COL_WEIGHT in df.columns:
                df[COL_WEIGHT] = df[COL_WEIGHT].astype(str).str.replace('"', '').astype(float)

    except Exception as e:
        print(f"Error loading or parsing data: {e}")
        return

    # --- Merge Data ---
    # Merging on ObjectID ensures we compare the exact same bottle
    print(f"Merging data on '{COL_ID}'...")
    df = pd.merge(df_true, df_pred, on=COL_ID, suffixes=('_true', '_pred'))

    metrics_list = []

    # ---------------------------------------------------------
    # 1. CLASSIFICATION METRICS
    # ---------------------------------------------------------
    # Assuming columns: Status_true / Status_pred
    col_true_class = f"{COL_CLASS}_true"
    col_pred_class = f"{COL_CLASS}_pred"

    if col_true_class in df.columns and col_pred_class in df.columns:
        y_true = df[col_true_class]
        y_pred = df[col_pred_class]

        metrics_list.append({'Metric': f'Precision ({POSITIVE_LABEL})', 'Value': precision_score(y_true, y_pred, pos_label=POSITIVE_LABEL, average='binary', zero_division=0)})
        metrics_list.append({'Metric': f'Recall ({POSITIVE_LABEL})', 'Value': recall_score(y_true, y_pred, pos_label=POSITIVE_LABEL, average='binary', zero_division=0)})
        metrics_list.append({'Metric': f'F2 Score (Beta={BETA_FACTOR})', 'Value': fbeta_score(y_true, y_pred, beta=BETA_FACTOR, pos_label=POSITIVE_LABEL, average='binary', zero_division=0)})
    else:
        print(f"Warning: Classification columns ({col_true_class}, {col_pred_class}) not found. Skipping classification metrics.")

    # ---------------------------------------------------------
    # 2. REGRESSION METRICS (Tarra Weight)
    # ---------------------------------------------------------
    col_true_weight = f"{COL_WEIGHT}_true"
    col_pred_weight = f"{COL_WEIGHT}_pred"

    if col_true_weight in df.columns and col_pred_weight in df.columns:
        # Filter: Only calculate metrics where Tarra was actually read (Weight > 0)
        # Since we don't have a separate flag, we assume valid weight > 0 means tarra read.
        df_weights = df[(df[col_true_weight] > 0) & (df[col_pred_weight] > 0)].copy()
        
        if not df_weights.empty:
            error = df_weights[col_pred_weight] - df_weights[col_true_weight]

            # Dangerous Fills (> 500g error)
            dangerous_count = (error.abs() > DANGEROUS_THRESHOLD).sum()
            metrics_list.append({'Metric': 'Dangerous Fills (>500g)', 'Value': dangerous_count})

            # Stdev
            metrics_list.append({'Metric': 'Stdev of Error (g)', 'Value': np.std(error)})

            # MAE / RMSE
            metrics_list.append({'Metric': 'MAE', 'Value': mean_absolute_error(df_weights[col_true_weight], df_weights[col_pred_weight])})
            metrics_list.append({'Metric': 'RMSE', 'Value': np.sqrt(mean_squared_error(df_weights[col_true_weight], df_weights[col_pred_weight]))})
            metrics_list.append({'Metric': 'Sample Count (Weight)', 'Value': len(df_weights)})
        else:
            metrics_list.append({'Metric': 'Weight Metrics', 'Value': 'No valid weight samples'})
    else:
         print(f"Warning: Weight columns ({col_true_weight}) not found.")

    # ---------------------------------------------------------
    # 3. EXPORT
    # ---------------------------------------------------------
    if metrics_list:
        report_df = pd.DataFrame(metrics_list)
        report_df.to_excel(OUTPUT_EXCEL_PATH, index=False)
        print(f"\nSaved: {OUTPUT_EXCEL_PATH}")
        print(report_df)
    else:
        print("No metrics generated.")

if __name__ == "__main__":
    calculate_performance()