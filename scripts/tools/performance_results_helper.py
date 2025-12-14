from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, accuracy_score, precision_recall_fscore_support

# ================= CONFIGURATION =================
predictions_file  = 'Mtrain4_2025-12-14_20h20m.csv'

script_dir = Path(__file__).resolve().parent
project_root = script_dir.parent.parent

PREDICTIONS_PATH  = project_root / "output_data" / predictions_file 
GROUND_TRUTH_PATH = project_root / "ground_truth" / "ground_truth.csv"
OUTPUT_EXCEL_PATH = project_root / "performance_results" / "performance.xlsx"

# --- Column Definitions ---
COL_ID = 'ObjectID'
COL_WEIGHT = 'Tarra_Weight'
COL_STATUS = 'Status'  # Expected values: 'Push', 'Fill'

# Additional columns available
COL_TS_IN = 'Timestamp_in'
COL_TS_OUT = 'Timestamp_out'
COL_DURATION = 'Duration'
COL_CAMS = 'Detected_cams'
COL_COLOR = 'Color'
COL_YEAR = 'Year'

# Thresholds
CRITICAL_WEIGHT_ERROR_GRAMS = 500 

def calculate_strict_performance():
    print("--- Processing STRICT metrics ---")
    
    # 1. Load Data
    try:
        df_true = pd.read_csv(GROUND_TRUTH_PATH)
        df_pred = pd.read_csv(PREDICTIONS_PATH)
    except Exception as e:
        print(f"Error loading files: {e}")
        return

    # 2. Clean Data 
    def clean_cols(df):
        # Weight Cleaning: Handle "26,2kg", "21.5kg", "Error", "?"
        if COL_WEIGHT in df.columns:
            s = df[COL_WEIGHT].astype(str).str.lower()
            # Remove units, quotes, spaces
            s = s.str.replace('kg', '').str.replace('"', '').str.strip()
            # Replace comma with dot for float conversion
            s = s.str.replace(',', '.')
            # Convert to numeric (coercing errors to NaN)
            df[COL_WEIGHT] = pd.to_numeric(s, errors='coerce')

        # Status Cleaning: Normalize text only (no mapping to ok/nok)
        if COL_STATUS in df.columns:
            # Remove quotes and whitespace, convert to lower case for comparison
            df[COL_STATUS] = df[COL_STATUS].astype(str).str.replace('"', '').str.strip().str.lower()
            
        return df

    df_true = clean_cols(df_true)
    df_pred = clean_cols(df_pred)

    # 3. Merge
    df_true[COL_ID] = df_true[COL_ID].astype(str)
    df_pred[COL_ID] = df_pred[COL_ID].astype(str)
    
    df = pd.merge(df_true, df_pred, on=COL_ID, suffixes=('_true', '_pred'))
    
    metrics_list = []
    
    w_true, w_pred = f"{COL_WEIGHT}_true", f"{COL_WEIGHT}_pred"
    s_true, s_pred = f"{COL_STATUS}_true", f"{COL_STATUS}_pred"

    # =========================================================
    # A. WEIGHT ANALYSIS (Metrics in KG)
    # =========================================================
    if w_true in df.columns and w_pred in df.columns:
        df_w = df.dropna(subset=[w_true, w_pred])
        if not df_w.empty:
            # Calculate absolute error in KG
            error_kg = df_w[w_pred] - df_w[w_true]
            
            # For threshold checking, we still use grams (internal logic)
            error_grams = error_kg.abs() * 1000
            bad_reads = (error_grams > CRITICAL_WEIGHT_ERROR_GRAMS).sum()
            
            # Metrics: MAE and StDev in KG
            mae_kg = mean_absolute_error(df_w[w_true], df_w[w_pred]) 
            stdev_kg = np.std(error_kg)
            
            metrics_list.append({'Metric': 'Critical Reading Failures (>500g error)', 'Value': bad_reads})
            metrics_list.append({'Metric': 'MAE (Mean Abs Error in KG)', 'Value': mae_kg})
            metrics_list.append({'Metric': 'StDev of Error (KG)', 'Value': stdev_kg})

    # =========================================================
    # B. CLASSIFICATION & SAFETY (Using Push/Fill)
    # =========================================================
    if s_true in df.columns and s_pred in df.columns:
        df_s = df.dropna(subset=[s_true])
        # Fill NaN predictions
        df_s[s_pred] = df_s[s_pred].fillna('unknown')
        
        if not df_s.empty:
            y_true = df_s[s_true]
            y_pred = df_s[s_pred]
            
            # 1. Standard Metrics
            acc = accuracy_score(y_true, y_pred)
            prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='macro', zero_division=0)
            
            # 2. Safety Critical Misses (Label)
            # Logic: True was 'push' (bad/reject), but Prediction was 'fill' (good/accept)
            dangerous_label_miss = ((y_true == 'push') & (y_pred == 'fill')).sum()

            # 3. Dangerous Weight Pass (Physical Safety)
            # Logic: Weight error > 500g AND Prediction was 'fill'
            if w_true in df.columns:
                w_err_g = (df[w_pred] - df[w_true]).abs() * 1000
                dangerous_phys_pass = ((w_err_g > CRITICAL_WEIGHT_ERROR_GRAMS) & (y_pred == 'fill')).sum()
                metrics_list.append({'Metric': 'Dangerous Fills (Error > 500g & passed)', 'Value': dangerous_phys_pass})

            metrics_list.append({'Metric': 'Classification Accuracy', 'Value': acc})
            metrics_list.append({'Metric': 'Macro Precision', 'Value': prec})
            metrics_list.append({'Metric': 'Macro Recall', 'Value': rec})
            metrics_list.append({'Metric': 'Macro F1-Score', 'Value': f1})
            metrics_list.append({'Metric': 'Safety Critical Misses (Label)', 'Value': dangerous_label_miss})

    # Output
    if metrics_list:
        report_df = pd.DataFrame(metrics_list)
        try:
            report_df.to_excel(OUTPUT_EXCEL_PATH, index=False)
            print(f"\nDone. Strict metrics saved to {OUTPUT_EXCEL_PATH}")
            print(report_df)
        except Exception as e:
            print(f"Error saving Excel: {e}")

if __name__ == "__main__":
    calculate_strict_performance()