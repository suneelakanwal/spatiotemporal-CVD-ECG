from IPython import get_ipython
from IPython.display import display
from google.colab import files
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.experimental import enable_iterative_imputer # For IterativeImputer
from sklearn.impute import IterativeImputer # More advanced imputation
from sklearn.preprocessing import RobustScaler # Robust to outliers
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer # To apply transformations to specific columns
from sklearn.model_selection import train_test_split # For splitting data (not used in final model training block, but useful for initial exploration)
from imblearn.over_sampling import SMOTE # To handle class imbalance
from scipy.stats.mstats import winsorize # For outlier handling (optional, RobustScaler helps too)




try:
    df = pd.read_csv("framingham.csv")
    print("✅ Dataset 'framingham.csv' loaded successfully.")
    print(f"Initial dataset shape: {df.shape}")
except FileNotFoundError:
    print("Error: framingham.csv not found. Please make sure the file is uploaded or in the correct directory.")
    
    pass 


if 'df' in locals() and df is not None:
    print("\n--- Dataset Info ---")
    df.info()

    print("\n--- First 5 Rows ---")
    display(df.head())

    print("\n--- Descriptive Statistics ---")
    display(df.describe())

    print("\n--- Missing Values ---")
    print(df.isnull().sum().sort_values(ascending=False))


    plt.figure(figsize=(12, 6))
    # Check if there are any missing values before plotting heatmap to avoid error with all non-null data
    if df.isnull().sum().sum() > 0:
        sns.heatmap(df.isnull(), cbar=False, cmap='viridis')
        plt.title('Missing Values Heatmap')
        plt.show()
    else:
        print("\nNo missing values to display in heatmap.")


    missing_counts = df.isnull().sum()
    missing_counts = missing_counts[missing_counts > 0].sort_values(ascending=False)
    if not missing_counts.empty:
        plt.figure(figsize=(10, 6))
        missing_counts.plot(kind='bar')
        plt.title('Count of Missing Values per Column')
        plt.ylabel('Number of Missing Values')
        plt.xlabel('Columns')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.show()
    else:
        print("No missing values found in the initial dataset.")


    plt.figure(figsize=(6, 4))
    sns.countplot(x=df['TenYearCHD'])
    plt.title('Distribution of Target Variable (TenYearCHD) - Before SMOTE')
    plt.xlabel('TenYearCHD')
    plt.ylabel('Count')
    plt.xticks([0, 1], ['No CHD (0)', 'CHD (1)'])
    plt.show()
else:
    print("DataFrame not loaded. Skipping initial visualizations.")



if 'df' in locals() and df is not None:
    print("\n--- Performing Feature Engineering ---")

    df_engineered = df.copy()

   
    df_engineered['pulse_pressure'] = df_engineered['sysBP'] - df_engineered['diaBP']
    df_engineered['age_squared'] = df_engineered['age'] ** 2

   
    df_engineered['totChol_filled'] = df_engineered['totChol'].fillna(df_engineered['totChol'].median())
    df_engineered['BMI_filled'] = df_engineered['BMI'].fillna(df_engineered['BMI'].median()).replace(0, 1e-5)
    df_engineered['sysBP_filled'] = df_engineered['sysBP'].fillna(df_engineered['sysBP'].median())
    df_engineered['diaBP_filled'] = df_engineered['diaBP'].fillna(df_engineered['diaBP'].median()).replace(0, 1e-5)
    df_engineered['cigsPerDay_filled'] = df_engineered['cigsPerDay'].fillna(0) 
    df_engineered['currentSmoker_filled'] = df_engineered['currentSmoker'].fillna(0) 
    df_engineered['glucose_filled'] = df_engineered['glucose'].fillna(df_engineered['glucose'].median()).replace(0, 1e-5)
    
    df_engineered['BPMeds_filled'] = df_engineered['BPMeds'].fillna(0) 

    df_engineered['cholesterol_BMI_ratio'] = df_engineered['totChol_filled'] / df_engineered['BMI_filled']
    df_engineered['bp_ratio'] = df_engineered['sysBP_filled'] / df_engineered['diaBP_filled']
    df_engineered['cigs_per_year'] = df_engineered['cigsPerDay_filled'] * (df_engineered['age'] - df_engineered['BPMeds_filled'] * 5) 
    df_engineered['glucose_log'] = np.log(df_engineered['glucose_filled'] + 1) 

    
    df_engineered['age_chol_interaction'] = df_engineered['age'] * df_engineered['totChol_filled']
    df_engineered['age_sysBP_interaction'] = df_engineered['age'] * df_engineered['sysBP_filled']
    df_engineered['age_diaBP_interaction'] = df_engineered['age'] * df_engineered['diaBP_filled']
    df_engineered['age_glucose_interaction'] = df_engineered['age'] * df_engineered['glucose_filled']
    df_engineered['age_heartRate_interaction'] = df_engineered['age'] * df_engineered['heartRate'].fillna(df_engineered['heartRate'].median()) # Handle HR NaN



    df_engineered['BMI_squared'] = df_engineered['BMI_filled'] ** 2
    df_engineered['heartRate_squared'] = df_engineered['heartRate'].fillna(df_engineered['heartRate'].median()) ** 2

    df_engineered['chol_sysBP_interaction'] = df_engineered['totChol_filled'] * df_engineered['sysBP_filled']

   
    df_engineered['cholesterol_rolling_mean_5'] = df_engineered['totChol'].rolling(window=5, min_periods=1).mean()
    df_engineered['sysBP_rolling_mean_5'] = df_engineered['sysBP'].rolling(window=5, min_periods=1).mean()
    df_engineered['glucose_ema_10'] = df_engineered['glucose'].ewm(span=10, adjust=False, min_periods=1).mean()


    df_engineered = df_engineered.drop(columns=[col for col in df_engineered.columns if '_filled' in col])

    print(f"DataFrame shape after Feature Engineering: {df_engineered.shape}")


else:
    print("DataFrame not loaded. Skipping feature engineering.")


## Preprocessing Pipeline (Imputation, Scaling) and Class Imbalance Handling

if 'df_engineered' in locals() and df_engineered is not None:

    print("\n Applying Preprocessing Pipeline and SMOTE ")

    target_col = "TenYearCHD"

    if target_col not in df_engineered.columns:
        print(f"Error: Target column '{target_col}' not found in the DataFrame.")
       
        exit()

  
    feature_cols_final = [col for col in df_engineered.select_dtypes(include=[np.number]).columns if col != target_col]
    
    feature_cols_final = [col for col in feature_cols_final if col in df_engineered.columns and pd.api.types.is_numeric_dtype(df_engineered[col])]

    X = df_engineered[feature_cols_final]
    y = df_engineered[target_col]

    print(f"Features shape before preprocessing: {X.shape}")
    print(f"Target shape: {y.shape}")
    print(f"Missing values in features before preprocessing: {X.isnull().sum().sum()}")



    numerical_features = feature_cols_final

    numerical_transformer = Pipeline(steps=[
        ('imputer', IterativeImputer(max_iter=15, random_state=seed, n_nearest_features=5)), # Increased max_iter, added n_nearest_features
        ('scaler', RobustScaler())
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numerical_transformer, numerical_features)
        ],
        remainder='passthrough' 
    )

  
    X_processed_array = preprocessor.fit_transform(X)

  
    X_processed_df = pd.DataFrame(X_processed_array, columns=numerical_features)

    print(f"\nFeatures shape after preprocessing: {X_processed_df.shape}")
    print(f"Missing values in features after preprocessing: {X_processed_df.isnull().sum().sum()}") 


    print("\nApplying SMOTE to balance classes...")
    smote = SMOTE(sampling_strategy='auto', random_state=seed) 

    X_resampled, y_resampled = smote.fit_resample(X_processed_df, y)

    print(f"Features shape after SMOTE: {X_resampled.shape}")
    print(f"Target shape after SMOTE: {y_resampled.shape}")
    print("Class distribution after SMOTE:")
    print(pd.Series(y_resampled).value_counts())


    df_processed_balanced = pd.DataFrame(X_resampled, columns=X_processed_df.columns)
    df_processed_balanced[target_col] = y_resampled.values 

    output_filename = "processed_balanced_data.csv"
    df_processed_balanced.to_csv(output_filename, index=False)
    print(f"\n Processed and balanced data saved to '{output_filename}' for next steps.")

else:
    print("Engineered DataFrame not available. Skipping preprocessing and SMOTE.")



if 'df_processed_balanced' in locals() and df_processed_balanced is not None:
    print("\n Visualizing Distributions After Preprocessing and SMOTE")

 
    feature_cols_final = df_processed_balanced.columns.tolist()
    if target_col in feature_cols_final:
        feature_cols_final.remove(target_col)

   
    example_features_post = ['age', 'totChol', 'sysBP', 'glucose', 'age_chol_interaction', 'cholesterol_BMI_ratio'] # Example features
    example_features_post = [f for f in example_features_post if f in feature_cols_final] # Filter for existing columns

    if example_features_post:
        print(f"Visualizing distributions of selected features after preprocessing and SMOTE: {example_features_post}")
        n_features_to_plot = len(example_features_post)
     
        fig, axes = plt.subplots(n_features_to_plot, 1, figsize=(8, n_features_to_plot * 4))
       
        axes = axes.flatten() if n_features_to_plot > 1 else [axes]

        for i, feature_name in enumerate(example_features_post):
            sns.histplot(df_processed_balanced[feature_name], bins=30, kde=True, ax=axes[i])
            axes[i].set_title(f'Distribution of Processed Feature: {feature_name}')
            axes[i].set_xlabel('Scaled Value')
            axes[i].set_ylabel('Frequency')

        plt.tight_layout()
        plt.show()
    else:
        print("No example features found in the processed and balanced dataset for distribution plotting.")

    plt.figure(figsize=(6, 4))
    sns.countplot(x=df_processed_balanced[target_col])
    plt.title('Distribution of Target Variable (TenYearCHD) - After SMOTE')
    plt.xlabel('TenYearCHD')
    plt.ylabel('Count')
    plt.xticks([0, 1], ['No CHD (0)', 'CHD (1)'])
    plt.show()

else:
    print("Processed and balanced DataFrame not available. Skipping post-processing visualizations.")

