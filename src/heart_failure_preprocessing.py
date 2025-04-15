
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


num_cols = df.select_dtypes(include=np.number).columns.tolist()
print("\nNumeric columns identified for imputation:", num_cols)


imputer = SimpleImputer(strategy='median')
df[num_cols] = imputer.fit_transform(df[num_cols])


print("\nMissing values after imputation:")
print(df.isnull().sum())



df['age_raw'] = df['age'].copy()  


scaler = StandardScaler()
df[num_cols] = scaler.fit_transform(df[num_cols])


cols_to_plot = num_cols[:3]  
df[cols_to_plot].hist(bins=20, figsize=(12, 5))
plt.suptitle("Distributions of Scaled Numerical Features")
plt.show()


age_bins = [20, 40, 50, 60, 80]  
age_labels = [1, 2, 3, 4]        
df['time_step'] = pd.cut(df['age_raw'], bins=age_bins, labels=age_labels, include_lowest=True)


print("\nDistribution of pseudo time_step based on 'age_raw':")
print(df['time_step'].value_counts())


df_sorted = df.sort_values('age_raw').reset_index(drop=True)

def create_sliding_windows(data, window_size):
    """
    Creates overlapping sliding windows on the dataset.
    
    Args:
        data (pd.DataFrame): The data to be windowed.
        window_size (int): The length of each window.
    
    Returns:
        np.array: Array of sliding window sequences.
    """
    X_windows = []
    for i in range(len(data) - window_size + 1):
        window = data.iloc[i:i+window_size].values
        X_windows.append(window)
    return np.array(X_windows)


features_for_seq = [col for col in df_sorted.columns if col not in ['TenYearCHD', 'age_raw']]
window_size = 5  # Example window size
sequences = create_sliding_windows(df_sorted[features_for_seq], window_size)
print("\nShape of simulated sequences (sliding windows):", sequences.shape)


if 'TenYearCHD' in df.columns:
    print("\nClass distribution for 'TenYearCHD':")
    class_counts = df['TenYearCHD'].value_counts()
    print(class_counts)

    plt.figure(figsize=(6, 4))
    sns.barplot(x=class_counts.index, y=class_counts.values, palette='viridis')
    plt.title("Class Distribution of 'TenYearCHD'")
    plt.xlabel("TenYearCHD Status")
    plt.ylabel("Count")
    plt.show()
else:
    print("\nWarning: 'TenYearCHD' column not found. Please confirm the target variable.")



if 'TenYearCHD' in df.columns:
    X = df.drop(columns=['TenYearCHD'])
    y = df['TenYearCHD']

   .
    X_train, X_test, y_train, y_test = train_test_split(df, y, test_size=0.2, random_state=42)
    print("\nTraining set shape:", X_train.shape)
    print("Testing set shape:", X_test.shape)
else:
    print("\nWarning: 'TenYearCHD' column not found. Please confirm the target variable.")
