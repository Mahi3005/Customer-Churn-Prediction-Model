import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder,StandardScaler
import warnings
warnings.filterwarnings('ignore')

print("Now we are performing the data cleaning task")

df=pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')

df_clean = df.copy()

print("handling the total charge issue")
print(f"Before cleaning - TotalCharges dtype: {df_clean['TotalCharges'].dtype}")

#as we can see it is object but we want it in numeric

df_clean['TotalCharges'] = pd.to_numeric(df_clean['TotalCharges'],errors='coerce')

print(f"After conversion - TotalCharges dtype: {df_clean['TotalCharges'].dtype}")

print(f"Missing values in TotalCharges: {df_clean['TotalCharges'].isnull().sum()}")


# Check the rows with missing TotalCharges
missing_total_charges = df_clean[df_clean['TotalCharges'].isnull()]
print("\nRows with missing TotalCharges:")
print(missing_total_charges[['customerID', 'tenure', 'MonthlyCharges', 'TotalCharges']])

df_clean['TotalCharges'] = df_clean['TotalCharges'].fillna(0)



print(f"\nAfter filling missing values - Missing values in TotalCharges: {df_clean['TotalCharges'].isnull().sum()}")

print("\n2. HANDLING CATEGORICAL VALUES:")

# List of columns that have "No internet service" which should be same as "No"
service_columns = ['OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 
                   'TechSupport', 'StreamingTV', 'StreamingMovies']


for col in service_columns:
    df_clean[col] = df_clean[col].replace('No internet service', 'No')

print("Consolidated 'No internet service' to 'No' in service columns")


# Verify the changes
print("\nUnique values after consolidation:")
for col in service_columns[:3]:  # Show first 3 as sample
    print(f"{col}: {df_clean[col].unique()}")

print("\n3. ENCODING TARGET VARIABLE:")

# Convert Churn to binary (Yes=1, No=0)
df_clean['Churn'] = df_clean['Churn'].map({'Yes': 1, 'No': 0})
print("Target variable 'Churn' encoded:")
print(df_clean['Churn'].value_counts())

print("\n4. IDENTIFYING FEATURE TYPES:")

# Drop customerID as it's not useful for modeling
df_clean = df_clean.drop('customerID', axis=1)

# Categorical columns (for one-hot encoding)
categorical_cols = ['gender', 'Partner', 'Dependents', 'PhoneService', 
                   'MultipleLines', 'InternetService', 'OnlineSecurity', 
                   'OnlineBackup', 'DeviceProtection', 'TechSupport', 
                   'StreamingTV', 'StreamingMovies', 'Contract', 
                   'PaperlessBilling', 'PaymentMethod']

# Numerical columns (for scaling)
numerical_cols = ['tenure', 'MonthlyCharges', 'TotalCharges', 'SeniorCitizen']

print(f"Categorical columns: {len(categorical_cols)}")
print(f"Numerical columns: {len(numerical_cols)}")

print("\n5. EXPLORING FEATURE CORRELATIONS:")

# Create correlation matrix with target
plt.figure(figsize=(10, 8))

# Select only numerical features for correlation matrix
corr_matrix = df_clean[numerical_cols + ['Churn']].corr()

sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, fmt='.2f')
plt.title('Correlation Matrix - Numerical Features with Churn')
plt.tight_layout()
plt.show()

print("Correlation with Churn:")
print(corr_matrix['Churn'].sort_values(ascending=False))

print("\n6. CHECKING FOR OUTLIERS:")

plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
sns.boxplot(data=df_clean, y='tenure')
plt.title('Tenure Distribution')

plt.subplot(1, 3, 2)
sns.boxplot(data=df_clean, y='MonthlyCharges')
plt.title('Monthly Charges Distribution')

plt.subplot(1, 3, 3)
sns.boxplot(data=df_clean, y='TotalCharges')
plt.title('Total Charges Distribution')

plt.tight_layout()
plt.show()

print("\n7. FINAL DATASET SUMMARY:")
print(f"Cleaned dataset shape: {df_clean.shape}")
print(f"Data types:\n{df_clean.dtypes.value_counts()}")
print(f"\nMissing values:\n{df_clean.isnull().sum().sum()}")  # Should be 0

print("\n8. SAVE CLEANED DATASET:")
df_clean.to_csv('cleaned_churn_data.csv', index=False)
print("Cleaned dataset saved as 'cleaned_churn_data.csv'")

print("\n=== DATA CLEANING COMPLETE ===")
print("Key actions taken:")
print("✓ Fixed TotalCharges data type and missing values")
print("✓ Consolidated 'No internet service' to 'No'")
print("✓ Encoded target variable (Churn: Yes=1, No=0)")
print("✓ Removed customerID")
print("✓ Identified feature types for preprocessing")
print("✓ Saved cleaned dataset")

print(f"\nFinal dataset ready for feature engineering: {df_clean.shape}")
print(f"Churn distribution: {df_clean['Churn'].value_counts().to_dict()}")