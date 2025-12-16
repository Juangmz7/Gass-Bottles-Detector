import pandas as pd
import numpy as np
import os

# ---------------------------------------------
#  Utility Functions
# ---------------------------------------------

def parse_weight_kg_to_g(value):
    """
    Convert textual weight values like '3kg' or '9kg' into integer grams.
    If value is missing or corrupted, return NaN.
    """
    if value is None:
        return np.nan

    try:
        s = str(value).lower().strip()
        if s.endswith("kg"):
            s = s.replace("kg", "")
        number = float(s)
        return int(number * 1000)
    except:
        return np.nan


def safe_get(df, col):
    """
    Returns df[col] if it exists, otherwise returns a column of NaN.
    Prevents exceptions when a column is missing.
    """
    if col in df.columns:
        return df[col]
    return pd.Series([np.nan] * len(df), index=df.index)


# ---------------------------------------------
#  Core Function
# ---------------------------------------------

def calculate_strict_performance():
    print("--- Processing WS8 Strict Metrics ---")

    pred_path = "output_data/Mtrain_2025-11-30_16h39m.csv"
    true_path = "../output_data/ground_truth/ground_truth.csv"

    if not os.path.exists(pred_path) or not os.path.exists(true_path):
        print("[ERROR] Missing input CSV files.")
        return

    # Load both CSVs
    df_pred = pd.read_csv(pred_path)
    df_true = pd.read_csv(true_path)

    print(f"[DEBUG] Pred Columns: {list(df_pred.columns)}")
    print(f"[DEBUG] True Columns: {list(df_true.columns)}")

    # Standard column names for matching
    ID_COL = "ObjectID"

    if ID_COL not in df_pred or ID_COL not in df_true:
        print("[ERROR] Both files must contain ObjectID.")
        return

    # Merge predictions and ground truth
    df = df_pred.merge(df_true, on=ID_COL, suffixes=("_pred", "_true"))
    print(f"[INFO] Matched {len(df)} bottles.")

    if len(df) == 0:
        print("[WARN] No matching ObjectIDs found.")
        return

    # ---------------------------------------------
    # Weight Processing
    # ---------------------------------------------

    # Parse weight strings such as "9kg"
    df["Weight_true_g"] = safe_get(df, "Tarra_Weight_true").apply(parse_weight_kg_to_g)
    df["Weight_pred_g"] = safe_get(df, "Tarra_Weight_pred").apply(parse_weight_kg_to_g)

    # Compute delta if possible
    mask_valid = df["Weight_true_g"].notna() & df["Weight_pred_g"].notna()

    if mask_valid.sum() == 0:
        print("[WARN] No rows with both true and predicted weight available for RMSE.")
        rmse_value = np.nan
        mae_value = np.nan
    else:
        df["Weight_Delta_g"] = (df["Weight_pred_g"] - df["Weight_true_g"]).abs()

        mae_value = df.loc[mask_valid, "Weight_Delta_g"].mean()
        rmse_value = np.sqrt(np.mean(df.loc[mask_valid, "Weight_Delta_g"] ** 2))

    # ---------------------------------------------
    # OK/NOK Classification Metrics
    # ---------------------------------------------

    ok_pred = safe_get(df, "ok/nok_pred")
    ok_true = safe_get(df, "ok/nok_true")

    # treat "ok" as True, "nok" as False
    y_pred = ok_pred.fillna("ok").astype(str).str.lower() == "nok"
    y_true = ok_true.fillna("ok").astype(str).str.lower() == "nok"

    tp = np.sum((y_pred == True) & (y_true == True))
    fp = np.sum((y_pred == True) & (y_true == False))
    fn = np.sum((y_pred == False) & (y_true == True))

    precision_nok = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall_nok = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    if precision_nok + recall_nok == 0:
        f3 = 0.0
    else:
        f3 = (10 * precision_nok * recall_nok) / (9 * precision_nok + recall_nok)

    # ---------------------------------------------
    # Final Report DataFrame
    # ---------------------------------------------

    results = pd.DataFrame({
        "Metric": [
            "MAE (kg)",
            "RMSE (kg)",
            "Precision (nok)",
            "Recall (nok)",
            "F3-Score"
        ],
        "Value": [
            mae_value / 1000,
            rmse_value / 1000,
            precision_nok,
            recall_nok,
            f3
        ]
    })

    # Save to Excel
    output_path = "../output_data/performance_WS8.xlsx"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    results.to_excel(output_path, index=False)

    print(f"\n[SUCCESS] Report saved to {output_path}")
    print(results)


# ---------------------------------------------
#  Script Entry Point
# ---------------------------------------------

if __name__ == "__main__":
    calculate_strict_performance()