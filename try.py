import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df=pd.read_csv('Titanic-Dataset.csv')
print(df.head())
# print(df.info())

# Question 1. mean median amd std
print(df.describe())


# Question 2:Histogram and Boxplot for Age and Fare

# Age histogram 
plt.figure()
plt.hist(df['Age'].dropna(), bins=20)
plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Frequency")
plt.show() 

# Age Boxplot
plt.figure()
plt.boxplot(df['Age'].dropna())
plt.title("Age Boxplot")
plt.show()

# Fare Histogram
plt.figure()
plt.hist(df['Fare'], bins=20)
plt.title("Fare Distribution")
plt.xlabel("Fare")
plt.ylabel("Frequency")
plt.show()

# Fare Boxplot
plt.figure()
plt.boxplot(df['Fare'])
plt.title("Fare Boxplot")
plt.show()

# Q3:3.Use pairplot/correlation matrix for feature relationships

# Pairplot
numeric_df = df[['Survived', 'Pclass', 'Age', 'SibSp', 'Parch', 'Fare']]
plt.figure(figsize=(12,14))

sns.pairplot(numeric_df)
plt.show()

# Correlation Matrix
plt.figure(figsize=(8,6))

corr = numeric_df.corr()

sns.heatmap(corr, annot=True, cmap='coolwarm')
plt.title("Correlation Matrix")
plt.show()


# Q4:.Identify patterns, trends, or anomalies in the data.

# Patterns:Survival by gender
print(df.groupby('Sex')['Survived'].mean())

# Pattern: Survival by Pclass
print(df.groupby('Pclass')['Survived'].mean())

# Trend: Fare vs Survival
print(df.groupby('Survived')['Fare'].mean())


# Missing data anamolies
print(df.isnull().sum())

# Q5:.Make basic feature-level inferences from visuals.
# Inference: Higher survival rate for females
# Inference: Higher survival rate for higher classes (Pclass 1)
# Inference: Higher average fare for survivors
