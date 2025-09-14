import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

# Load dataset
df = pd.read_csv("train.csv")

# --- Part A: Data Transformation ---

# Convert categorical to numeric
df["Sex_num"] = df["Sex"].map({"male": 0, "female": 1})
df["Embarked_num"] = df["Embarked"].map({"S": 0, "C": 1, "Q": 2})

# Feature engineering
df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
df["IsAlone"] = (df["FamilySize"] == 1).astype(int)

# Log transform Fare
df["Fare_log"] = np.log1p(df["Fare"])

# Min-Max normalization for Age
scaler = MinMaxScaler()
df["Age_norm"] = scaler.fit_transform(df[["Age"]])

print("\nPreview of Transformed Data:\n", df[["Sex_num", "Embarked_num", "FamilySize", "IsAlone", "Fare_log", "Age_norm"]].head())

# --- Part B: Data Association ---

# Categorical vs Categorical
print("\nSurvival by Gender:\n", pd.crosstab(df["Sex"], df["Survived"]))
print("\nSurvival by Class:\n", pd.crosstab(df["Pclass"], df["Survived"]))
print("\nSurvival by Embarkation:\n", pd.crosstab(df["Embarked"], df["Survived"]))

# Categorical vs Numeric
print("\nAverage Age by Survival:\n", df.groupby("Survived")["Age"].mean())
print("\nAverage Fare by Survival:\n", df.groupby("Survived")["Fare"].mean())

# Correlation with survival
print("\nCorrelation with Survival:\n", df[["Survived", "Sex_num", "Pclass", "Embarked_num", "FamilySize", "IsAlone", "Fare_log", "Age_norm"]].corr()["Survived"])
