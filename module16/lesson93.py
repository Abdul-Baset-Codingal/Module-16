import pandas as pd

# Load Titanic dataset
df = pd.read_csv("train.csv")

# Drop missing Age and Fare values
df = df.dropna(subset=["Age", "Fare"])

# --- Quartiles for Age ---
Q1_age = df["Age"].quantile(0.25)
Q2_age = df["Age"].quantile(0.50)  # Median
Q3_age = df["Age"].quantile(0.75)
IQR_age = Q3_age - Q1_age

print("Overall Age Quartiles:")
print("Q1 (25%):", Q1_age)
print("Q2 (Median):", Q2_age)
print("Q3 (75%):", Q3_age)
print("IQR (Age):", IQR_age)

# Compare Age Quartiles for Survivors vs Non-Survivors
print("\nAge Quartiles by Survival:")
print(df.groupby("Survived")["Age"].quantile([0.25, 0.5, 0.75]))

# --- Quartiles for Fare ---
Q1_fare = df["Fare"].quantile(0.25)
Q2_fare = df["Fare"].quantile(0.50)
Q3_fare = df["Fare"].quantile(0.75)
IQR_fare = Q3_fare - Q1_fare

print("\nOverall Fare Quartiles:")
print("Q1 (25%):", Q1_fare)
print("Q2 (Median):", Q2_fare)
print("Q3 (75%):", Q3_fare)
print("IQR (Fare):", IQR_fare)

# Compare Fare Quartiles for Survivors vs Non-Survivors
print("\nFare Quartiles by Survival:")
print(df.groupby("Survived")["Fare"].quantile([0.25, 0.5, 0.75]))

# --- Extra: Quantiles (10%, 25%, 50%, 75%, 90%) ---
print("\nAge Quantiles (10%, 25%, 50%, 75%, 90%):")
print(df["Age"].quantile([0.10, 0.25, 0.50, 0.75, 0.90]))

print("\nFare Quantiles (10%, 25%, 50%, 75%, 90%):")
print(df["Fare"].quantile([0.10, 0.25, 0.50, 0.75, 0.90]))
