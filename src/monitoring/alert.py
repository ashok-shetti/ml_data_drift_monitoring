import os
from datetime import datetime
from src.utils.logger import get_logger

logger = get_logger(__name__)

def log_and_report_drift(drift_report, report_path="reports/drift_report.html"):
    drift_detected = False
    details = []
    
    for feature, stats in drift_report.items():
        if stats.get("drift"):
            drift_detected = True
            p_val = stats.get("p_value", 0.0)
            logger.warning(f"Drift detected in feature '{feature}' (p-value: {p_val:.4f})")
            details.append(f"<li><b>{feature}</b>: p-value = {p_val:.4f}</li>")
            
    if drift_detected:
        os.makedirs(os.path.dirname(report_path), exist_ok=True)
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        details_html = "\n                ".join(details)
        
        html_snippet = f"""
        <div style='border: 1px solid #ccc; margin-bottom: 10px; padding: 10px;'>
            <h3>Drift Alert - {timestamp}</h3>
            <ul>
                {details_html}
            </ul>
        </div>
        """
        
        with open(report_path, "a", encoding="utf-8") as f:
            f.write(html_snippet)
