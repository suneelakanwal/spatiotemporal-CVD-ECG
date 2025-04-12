# -*- coding: utf-8 -*-
"""Heart failure preprocessing.py"""

# Import essential libraries
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.impute import KNNImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

from google.colab import files
uploaded = files.upload()  # Upload 'framingham.csv' from  PC

import pandas as pd

# Load dataset
df = pd.read_csv('framingham.csv')
print("\n✅ Dataset Loaded Successfully!")
print("\n📌 First 5 Rows of the Dataset:")
print(df.head())

print("\n🔍 Shape of the Dataset:", df.shape)
print("\n🧾 Dataset Column Information:")
print(df.info())

print("\n🚨 Missing Values in Each Column:")
print(df.isnull().sum())

print("\n📊 Statistical Summary of Numerical Features:")
print(df.describe())

from sklearn.impute import KNNImputer

# Apply KNN Imputer
imputer = KNNImputer(n_neighbors=5)
df_imputed = pd.DataFrame(imputer.fit_transform(df), columns=df.columns)

print("\n✅ Missing Values Handled Using KNN Imputer")
print("\n🔍 Missing Values After Imputation:")
print(df_imputed.isnull().sum())

df_imputed['TenYearCHD'] = df_imputed['TenYearCHD'].astype(int)
print("\n🔧 Converted 'TenYearCHD' to Integer Type:")
print(df_imputed['TenYearCHD'].value_counts())

import seaborn as sns
import matplotlib.pyplot as plt

plt.figure(figsize=(12, 8))
sns.heatmap(df_imputed.corr(), annot=True, fmt='.2f', cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()

from sklearn.preprocessing import StandardScaler

X = df_imputed.drop('TenYearCHD', axis=1)
y = df_imputed['TenYearCHD']

scaler = StandardScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

print("\n Feature Scaling Done (Z-score Normalization):")
print(X_scaled.head())

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

print("\n Train-Test Split Done")
print("Training Set Shape:", X_train.shape)
print("Testing Set Shape:", X_test.shape)

sns.countplot(x=y)
plt.title("Target Class Distribution (0: No CHD, 1: CHD)")
plt.xlabel("TenYearCHD")
plt.ylabel("Count")
plt.show()
