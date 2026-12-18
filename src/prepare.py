
import pandas as pd
import yaml
import os

from sklearn.model_selection import train_test_split

# Load pipeline parameters
with open("params.yaml", "r") as file:
    params = yaml.safe_load(file)

# Load Diabetes dataset
data = pd.read_csv("data/diabetes.csv")

# Remove duplicate records
data.drop_duplicates(inplace=True)

# Separate features and target
X = data.drop(columns=["Outcome"])
y = data["Outcome"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=params["prepare"]["test_size"],
    random_state=params["prepare"]["random_state"],
    stratify=y
)

# Save training dataset
train_data = X_train.copy()
train_data["Outcome"] = y_train

# Save testing dataset
test_data = X_test.copy()
test_data["Outcome"] = y_test

os.makedirs("data", exist_ok=True)

train_data.to_csv("data/train.csv", index=False)
test_data.to_csv("data/test.csv", index=False)

print("Diabetes data preparation completed!")
print("Training records:", len(train_data))
print("Testing records:", len(test_data))
print("Training shape:", train_data.shape)
print("Testing shape:", test_data.shape)
