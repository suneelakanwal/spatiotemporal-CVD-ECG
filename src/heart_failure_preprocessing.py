

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


data_path = "framingham.csv"  
df = pd.read_csv(data_path)

print("First 5 rows of the dataset:")
print(df.head())


print("\nMissing values per column:")
print(df.isnull().sum())

plt.figure(figsize=(12, 6))
sns.heatmap(df.isnull(), cbar=False, cmap="viridis")
plt.title("Missing Values Heatmap")
plt.show()


target_col = "TenYearCHD"  

target = df[target_col]  
features = df.drop(columns=[target_col])


num_cols = features.select_dtypes(include=np.number).columns.tolist()
print("\nNumeric feature columns identified for imputation:", num_cols)


imputer = SimpleImputer(strategy="median")
features_imputed = pd.DataFrame(imputer.fit_transform(features), columns=features.columns)


features_imputed["age_raw"] = features_imputed["age"].copy()


scaler = StandardScaler()

cols_to_scale = [col for col in num_cols if col != "age"]
features_scaled = features_imputed.copy()
features_scaled[cols_to_scale] = scaler.fit_transform(features_imputed[cols_to_scale])


df_processed = features_scaled.copy()
df_processed[target_col] = target.values

age_bins = [20, 40, 50, 60, 80]     
age_labels = [1, 2, 3, 4]
df_processed["time_step"] = pd.cut(df_processed["age_raw"], bins=age_bins, labels=age_labels, include_lowest=True)

print("\nDistribution of pseudo time_step based on 'age_raw':")
print(df_processed["time_step"].value_counts())


df_sorted = df_processed.sort_values("age_raw").reset_index(drop=True)

def create_sliding_windows(data, window_size):
    """
    Create overlapping sliding windows from the DataFrame.
    """
    windows = []
    for i in range(len(data) - window_size + 1):
        window = data.iloc[i:i+window_size].values
        windows.append(window)
    return np.array(windows)


features_for_seq = [col for col in df_sorted.columns if col not in [target_col]]
window_size = 5  # Example window size.
sequences = create_sliding_windows(df_sorted[features_for_seq], window_size)
print("\nShape of simulated sequences (sliding windows):", sequences.shape)


print("\nClass distribution for 'TenYearCHD':")
class_counts = df_processed[target_col].value_counts()
print(class_counts)

plt.figure(figsize=(6, 4))
sns.barplot(x=class_counts.index, y=class_counts.values, palette="viridis")
plt.title("Class Distribution of 'TenYearCHD'")
plt.xlabel("TenYearCHD Status")
plt.ylabel("Count")
plt.show()


X = df_processed.drop(columns=[target_col])
y = df_processed[target_col]


X_train, X_test, y_train, y_test = train_test_split(df_processed, y, test_size=0.2, random_state=42, stratify=y)
print("\nTraining set shape:", X_train.shape)
print("Testing set shape:", X_test.shape)
