
import pandas as pd
import os

from scipy.stats import ks_2samp

reference_data = pd.read_csv("data/train.csv")
current_data = pd.read_csv("data/test.csv")

target_column = "Outcome"

reference_features = reference_data.drop(columns=[target_column])
current_features = current_data.drop(columns=[target_column])

results = []

print("========== DATA DRIFT REPORT ==========")

for column in reference_features.columns:

    statistic, p_value = ks_2samp(
        reference_features[column].dropna(),
        current_features[column].dropna()
    )

    status = "DRIFT DETECTED" if p_value < 0.05 else "NO DRIFT"

    results.append({
        "Feature": column,
        "KS Statistic": statistic,
        "P-value": p_value,
        "Status": status
    })

    print(
        f"{column}: KS={statistic:.4f}, "
        f"P-value={p_value:.4f}, {status}"
    )

# Save report
os.makedirs("reports", exist_ok=True)

drift_report = pd.DataFrame(results)

drift_report.to_csv(
    "reports/data_drift_report.csv",
    index=False
)

print("\nDrift report saved successfully!")
