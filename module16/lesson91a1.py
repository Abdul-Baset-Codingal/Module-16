# Titanic Survival Prediction - Part 1 (Statistics)

import pandas as pd

# 1. Load and Preview Data
df = pd.read_csv("train.csv")   # make sure the Titanic dataset is in the same folder
print("First 10 rows of the dataset:\n", df.head(10))
print("\nTotal passengers:", len(df))

# 2. Survival Rate (Overall Statistics)
survival_counts = df["Survived"].value_counts()
print("\nSurvival Counts:\n", survival_counts)

survival_percentage = df["Survived"].mean() * 100
print("Overall Survival Percentage: {:.2f}%".format(survival_percentage))

# 3. Survival by Gender
gender_survival = df.groupby("Sex")["Survived"].value_counts()
print("\nSurvival by Gender:\n", gender_survival)

gender_rate = df.groupby("Sex")["Survived"].mean() * 100
print("\nSurvival Percentage by Gender:\n", gender_rate)

# 4. Survival by Passenger Class
class_survival = df.groupby("Pclass")["Survived"].mean() * 100
print("\nSurvival Percentage by Passenger Class:\n", class_survival)

# 5. Age Statistics
print("\nAge Statistics (Overall):")
print("Average Age:", df["Age"].mean())
print("Minimum Age:", df["Age"].min())
print("Maximum Age:", df["Age"].max())

print("\nAverage Age of Survivors:", df[df["Survived"] == 1]["Age"].mean())
print("Average Age of Non-Survivors:", df[df["Survived"] == 0]["Age"].mean())

# 6. Fare Statistics
print("\nAverage Fare of Survivors:", df[df["Survived"] == 1]["Fare"].mean())
print("Average Fare of Non-Survivors:", df[df["Survived"] == 0]["Fare"].mean())

# --- Student Challenge ---
print("\n🧩 Challenge: Based on these statistics, which factors seem most important for survival?")
