import pandas as pd
from scipy.stats import ks_2samp


def load_reference_data(path):
    return pd.read_csv(path)


def detect_feature_drift(reference_df, incoming_df, threshold=0.05):
    drift_report = {}
    
    ref_num = reference_df.select_dtypes(include="number")
    inc_num = incoming_df.select_dtypes(include="number")
    common_cols = [col for col in ref_num.columns if col in inc_num.columns]
    
    for col in common_cols:
        ref_col = ref_num[col].dropna()
        inc_col = inc_num[col].dropna()
        
        if len(ref_col) == 0 or len(inc_col) == 0:
            continue
            
        stat, p_value = ks_2samp(ref_col, inc_col)
        
        drift_report[col] = {
            "p_value": float(p_value),
            "drift": bool(p_value < threshold)
        }
        
    return drift_report