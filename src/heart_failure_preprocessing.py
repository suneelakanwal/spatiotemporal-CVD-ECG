import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.impute import KNNImputer
from sklearn.preprocessing import RobustScaler, OneHotEncoder
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE 




df = pd.read_csv("framingham.csv")

print(" First 5 rows of the dataset:")
print(df.head())


target_col = "TenYearCHD"
target = df[target_col].astype(int)
features = df.drop(columns=[target_col])




print("\n Missing values per column:")
print(df.isnull().sum())

plt.figure(figsize=(10, 5))
sns.heatmap(df.isnull(), cbar=False, cmap="viridis")
plt.title("Missing Values Heatmap")
plt.show()


num_cols = features.select_dtypes(include=np.number).columns.tolist()
cat_cols = features.select_dtypes(exclude=np.number).columns.tolist()




knn_imputer = KNNImputer(n_neighbors=5)
features_imputed = pd.DataFrame(knn_imputer.fit_transform(features[num_cols]), columns=num_cols)

print("\n Missing values after KNN Imputation:")
print(features_imputed.isnull().sum())  




skewed_features = ["BMI", "glucose", "sysBP", "diaBP", "totChol"]
scaler = RobustScaler()
features_imputed[skewed_features] = scaler.fit_transform(features_imputed[skewed_features])

print("\n Statistics of scaled skewed features:")
print(features_imputed[skewed_features].describe())




encoder = OneHotEncoder(drop='first', sparse_output=False)
encoded_features = pd.DataFrame(encoder.fit_transform(features[cat_cols]), columns=encoder.get_feature_names_out(cat_cols))


features_final = pd.concat([features_imputed, encoded_features], axis=1)

print("\n Shape after encoding categorical features:", features_final.shape)




smote = SMOTE(sampling_strategy=1.0, random_state=42) 
X_resampled, y_resampled = smote.fit_resample(features_final, target)

print("\n Class distribution after SMOTE:")
print(pd.Series(y_resampled).value_counts())

plt.figure(figsize=(6, 4))
sns.barplot(x=pd.Series(y_resampled).value_counts().index, y=pd.Series(y_resampled).value_counts().values, palette="viridis")
plt.title("Class Distribution After SMOTE")
plt.xlabel("TenYearCHD Status")
plt.ylabel("Count")
plt.show()




X_train, X_test, y_train, y_test = train_test_split(X_resampled, y_resampled, test_size=0.2, stratify=y_resampled, random_state=42)

print("\n Final training set shape:", X_train.shape)
print(" Final testing set shape:", X_test.shape)




df_processed = pd.concat([features_final, pd.Series(target, name=target_col)], axis=1)
df_processed.to_csv("processed_data.csv", index=False)  #  Saves file for graph learning step
print(" Processed dataset saved as 'processed_data.csv'")




window_size = 5  
df_sorted = df_processed.sort_values("age").reset_index(drop=True)

def create_sliding_windows(data, window_size):
    """
    Create overlapping sliding windows from the dataset.
    """
    windows = []
    for i in range(len(data) - window_size + 1):
        window = data.iloc[i:i+window_size].values
        windows.append(window)
    return np.array(windows)


features_for_seq = [col for col in df_sorted.columns if col not in ['TenYearCHD', 'age_raw', 'time_step']]
print("\nFeatures used for sliding windows:", features_for_seq)  # Should print 15 columns.

sequences = create_sliding_windows(df_sorted[features_for_seq], window_size)
print("\nShape of simulated sequences (sliding windows):", sequences.shape)  # Expected: (num_samples, 5, 15)


np.save("sliding_windows.npy", sequences)
print(" Sliding window sequences saved as 'sliding_windows.npy'")
