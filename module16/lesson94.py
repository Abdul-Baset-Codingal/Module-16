import pandas as pd
import numpy as np

# Load dataset
df = pd.read_csv("train.csv")

# --- Part A: Statistics for Categorical Variables ---

print("\nSurvival Counts:")
print(df["Survived"].value_counts())

print("\nPassenger Class Counts:")
print(df["Pclass"].value_counts())

print("\nGender Counts:")
print(df["Sex"].value_counts())

print("\nEmbarked Counts:")
print(df["Embarked"].value_counts())

# Survival Rates by Category
print("\nSurvival Rate by Gender:")
print(df.groupby("Sex")["Survived"].mean() * 100)

print("\nSurvival Rate by Class:")
print(df.groupby("Pclass")["Survived"].mean() * 100)

print("\nSurvival Rate by Embarkation Port:")
print(df.groupby("Embarked")["Survived"].mean() * 100)

# --- Part B: Data Transformation ---

# Convert categorical to numeric
df["Sex_num"] = df["Sex"].map({"male": 0, "female": 1})
df["Embarked_num"] = df["Embarked"].map({"S": 0, "C": 1, "Q": 2})

print("\nPreview after transformation:\n", df[["Sex", "Sex_num", "Embarked", "Embarked_num"]].head())

# Create Family Size feature
df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
print("\nAverage Survival Rate by Family Size:")
print(df.groupby("FamilySize")["Survived"].mean() * 100)

# Normalize Fare using log transformation
df["Fare_log"] = np.log1p(df["Fare"])  # log(1+Fare)
print("\nOriginal Fare vs Log Fare (first 5 rows):")
print(df[["Fare", "Fare_log"]].head())
