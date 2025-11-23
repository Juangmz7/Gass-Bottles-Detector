import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, accuracy_score, precision_recall_fscore_support

# ================= CONFIGURATION =================
predictions_file  = 'Mtrain_2025-11-23_18h48m.csv' 
PREDICTIONS_PATH  = f'output_data/{predictions_file}' 
GROUND_TRUTH_PATH = '../output_data/ground_truth/ground_truth.csv'
OUTPUT_EXCEL_PATH = '../output_data/performance_strict.xlsx'

COL_ID = 'ObjectID'
COL_WEIGHT = 'Tarra_Weight'
COL_STATUS = 'ok/nok'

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

    # 2. Clean Data (Handle quotes and types)
    def clean_cols(df):
        if COL_WEIGHT in df.columns:
            # Convert KG to numeric, coerce errors
            df[COL_WEIGHT] = pd.to_numeric(df[COL_WEIGHT].astype(str).str.replace('"', ''), errors='coerce')
        if COL_STATUS in df.columns:
            # Normalize text
            df[COL_STATUS] = df[COL_STATUS].astype(str).str.replace('"', '').str.strip().str.lower()
        return df

    df_true = clean_cols(df_true)
    df_pred = clean_cols(df_pred)

    # 3. Merge
    df = pd.merge(df_true, df_pred, on=COL_ID, suffixes=('_true', '_pred'))
    
    metrics_list = []
    
    w_true, w_pred = f"{COL_WEIGHT}_true", f"{COL_WEIGHT}_pred"
    s_true, s_pred = f"{COL_STATUS}_true", f"{COL_STATUS}_pred"

    # =========================================================
    # A. WEIGHT ANALYSIS (Fixed Units: KG -> Grams)
    # =========================================================
    if w_true in df.columns and w_pred in df.columns:
        df_w = df.dropna(subset=[w_true, w_pred])
        if not df_w.empty:
            # Calculate absolute error in Grams
            error_kg = df_w[w_pred] - df_w[w_true]
            error_grams = error_kg.abs() * 1000
            
            # Metric: Count of bottles where reading was off by >500g
            bad_reads = (error_grams > CRITICAL_WEIGHT_ERROR_GRAMS).sum()
            
            # Metric: MAE in Grams
            mae_g = mean_absolute_error(df_w[w_true], df_w[w_pred]) 
            
            metrics_list.append({'Metric': 'Critical Reading Failures (>500g error)', 'Value': bad_reads})
            metrics_list.append({'Metric': 'MAE (Mean Abs Error in Grams)', 'Value': mae_g})
            metrics_list.append({'Metric': 'StDev of Error (Grams)', 'Value': np.std(error_kg)})

    # =========================================================
    # B. CLASSIFICATION & SAFETY (Fixed Logic)
    # =========================================================
    if s_true in df.columns and s_pred in df.columns:
        df_s = df.dropna(subset=[s_true])
        df_s[s_pred] = df_s[s_pred].fillna('unknown')
        
        if not df_s.empty:
            y_true = df_s[s_true]
            y_pred = df_s[s_pred]
            
            # 1. Accuracy (Overall correctness)
            acc = accuracy_score(y_true, y_pred)
            
            # 2. Macro Average (Treats classes equally, reveals failures in minority class)
            prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='macro', zero_division=0)
            
            # 3. Dangerous Fills (Safety Critical)
            # Logic: True=NOK (it was bad) AND Pred=OK (we let it pass)
            # Note: This checks the LABEL prediction
            dangerous_label_miss = ((y_true == 'nok') & (y_pred == 'ok')).sum()

            # 4. Dangerous Weight Pass (Physical Safety)
            # Logic: Weight error > 500g AND Pred=OK
            # This catches bottles where we read the weight wrong AND consequently passed it
            if w_true in df.columns:
                # Re-calculate error for these specific rows
                w_err_g = (df[w_pred] - df[w_true]).abs() * 1000
                dangerous_phys_pass = ((w_err_g > CRITICAL_WEIGHT_ERROR_GRAMS) & (y_pred == 'ok')).sum()
                metrics_list.append({'Metric': 'Dangerous Fills (Error > 500g & passed)', 'Value': dangerous_phys_pass})

            metrics_list.append({'Metric': 'Classification Accuracy', 'Value': acc})
            metrics_list.append({'Metric': 'Macro Precision (Honest)', 'Value': prec})
            metrics_list.append({'Metric': 'Macro Recall (Honest)', 'Value': rec})
            metrics_list.append({'Metric': 'Macro F1-Score', 'Value': f1})
            metrics_list.append({'Metric': 'Safety Critical Misses (Label)', 'Value': dangerous_label_miss})

    # Output
    if metrics_list:
        report_df = pd.DataFrame(metrics_list)
        report_df.to_excel(OUTPUT_EXCEL_PATH, index=False)
        print(f"\nDone. Strict metrics saved to {OUTPUT_EXCEL_PATH}")
        print(report_df)

if __name__ == "__main__":
    calculate_strict_performance()