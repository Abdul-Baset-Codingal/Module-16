import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("train.csv")

# --- Part A: Data Overview ---
print("Shape of dataset:", df.shape)
print("\nColumn info:\n", df.info())
print("\nMissing values:\n", df.isnull().sum())
print("\nDescriptive statistics:\n", df.describe())

# --- Part B: Univariate Analysis ---
print("\nGender Counts:\n", df["Sex"].value_counts())
print("\nPassenger Class Counts:\n", df["Pclass"].value_counts())
print("\nEmbarked Counts:\n", df["Embarked"].value_counts())

# --- Part C: Bivariate Analysis ---
df["FamilySize"] = df["SibSp"] + df["Parch"] + 1

print("\nSurvival Rate by Gender:\n", df.groupby("Sex")["Survived"].mean())
print("\nSurvival Rate by Class:\n", df.groupby("Pclass")["Survived"].mean())
print("\nSurvival Rate by Embarkation:\n", df.groupby("Embarked")["Survived"].mean())
print("\nSurvival Rate by Family Size:\n", df.groupby("FamilySize")["Survived"].mean())

print("\nAverage Age by Survival:\n", df.groupby("Survived")["Age"].mean())
print("\nAverage Fare by Survival:\n", df.groupby("Survived")["Fare"].mean())

# --- Part D: Visual EDA ---
sns.countplot(x="Sex", hue="Survived", data=df)
plt.title("Survival Count by Gender")
plt.show()

sns.countplot(x="Pclass", hue="Survived", data=df)
plt.title("Survival Count by Passenger Class")
plt.show()

sns.histplot(df["Age"].dropna(), kde=True)
plt.title("Age Distribution")
plt.show()

sns.boxplot(x="Survived", y="Age", data=df)
plt.title("Age vs Survival")
plt.show()

sns.boxplot(x="Survived", y="Fare", data=df)
plt.title("Fare vs Survival")
plt.show()

sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()
