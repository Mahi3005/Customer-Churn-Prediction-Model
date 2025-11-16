import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df=pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')

# Set up visualization style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")


## basic dataset over view

# print(df)

print("Shape of the dataset",{df.shape})
print("Number of customer",{df.shape[0]})
print("Number of feature",{df.shape[1]})

# now finding the missing value

print(df.info())
print(df.isnull().sum())

#checking for the duplicate customer id

print(df['customerID'].duplicated().sum())

## now we are examining the target variable (churn)

churn_count=df['Churn'].value_counts()
churn_precentage=df['Churn'].value_counts(normalize=True)*100

print(churn_count)
print(churn_precentage)

plt.subplot(1, 2, 2)
df['Churn'].value_counts().plot.pie(autopct='%1.1f%%', colors=['lightblue', 'lightcoral'])
plt.title('Churn Distribution - Percentage')

plt.tight_layout()
plt.show()


print(df.select_dtypes(include='object').columns)
print(df.select_dtypes(include='int').columns)
print(df.select_dtypes(include='float64').columns)


# 6. Check numerical features
print("\n6. NUMERICAL FEATURES SUMMARY:")
numerical_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
print(df[numerical_cols].describe())


# 7. Check categorical features
print("\n7. CATEGORICAL FEATURES SUMMARY:")
categorical_cols = ['gender', 'SeniorCitizen', 'Partner', 'Dependents', 'PhoneService', 
                   'MultipleLines', 'InternetService', 'OnlineSecurity', 'OnlineBackup',
                   'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies',
                   'Contract', 'PaperlessBilling', 'PaymentMethod']

print("\nUnique values in categorical columns:")
for col in categorical_cols:
    print(f"{col}: {df[col].unique()}")


# Check for empty spaces or special values
print("\nChecking for empty strings or special values:")
for col in df.columns:
    if df[col].dtype == 'object':
        empty_count = (df[col] == ' ').sum() + (df[col] == '').sum()
        if empty_count > 0:
            print(f"{col}: {empty_count} empty values")


# Special check for TotalCharges (known issue in this dataset)
print(f"\nTotalCharges unique values sample: {df['TotalCharges'].unique()[:10]}")


# Check if TotalCharges has non-numeric values
total_charges_numeric = pd.to_numeric(df['TotalCharges'], errors='coerce')
non_numeric_count = total_charges_numeric.isna().sum()
print(f"Non-numeric values in TotalCharges: {non_numeric_count}")


if non_numeric_count > 0:
    print("Non-numeric rows in TotalCharges:")
    print(df[total_charges_numeric.isna()][['customerID', 'tenure', 'TotalCharges']])


# 9. Basic relationships with target variable
print("\n9. CHURN RATES BY KEY CATEGORIES:")

key_columns = ['Contract', 'InternetService', 'PaymentMethod', 'SeniorCitizen']
for col in key_columns:
    print(f"\nChurn rate by {col}:")
    churn_rate = df.groupby(col)['Churn'].value_counts(normalize=True).unstack()['Yes'] * 100
    print(churn_rate)

# Visualize some key relationships
plt.figure(figsize=(15, 10))

plt.subplot(2, 2, 1)
sns.countplot(data=df, x='Contract', hue='Churn')
plt.title('Churn by Contract Type')
plt.xticks(rotation=45)

plt.subplot(2, 2, 2)
sns.countplot(data=df, x='InternetService', hue='Churn')
plt.title('Churn by Internet Service Type')
plt.xticks(rotation=45)

plt.subplot(2, 2, 3)
sns.histplot(data=df, x='tenure', hue='Churn', multiple="stack", bins=30)
plt.title('Churn by Tenure')

plt.subplot(2, 2, 4)
sns.histplot(data=df, x='MonthlyCharges', hue='Churn', multiple="stack", bins=30)
plt.title('Churn by Monthly Charges')

plt.tight_layout()
plt.show()

print("\n=== DATA EXPLORATION COMPLETE ===")
print("Key insights gathered. Ready for data cleaning in next step.")