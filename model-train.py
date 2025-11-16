import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

print("=== STEP 4: FEATURE ENGINEERING AND PREPROCESSING ===")

# Load the cleaned data
df_clean = pd.read_csv('cleaned_churn_data.csv')

print("1. PREPARING FEATURES AND TARGET:")
X = df_clean.drop('Churn', axis=1)
y = df_clean['Churn']

print(f"Features shape: {X.shape}")
print(f"Target shape: {y.shape}")
print(f"Churn distribution: {y.value_counts()}")

print("\n2. DEFINING FEATURE TYPES:")

# Categorical columns
categorical_cols = ['gender', 'Partner', 'Dependents', 'PhoneService', 
                   'MultipleLines', 'InternetService', 'OnlineSecurity', 
                   'OnlineBackup', 'DeviceProtection', 'TechSupport', 
                   'StreamingTV', 'StreamingMovies', 'Contract', 
                   'PaperlessBilling', 'PaymentMethod']

# Numerical columns
numerical_cols = ['tenure', 'MonthlyCharges', 'TotalCharges', 'SeniorCitizen']

print(f"Categorical features ({len(categorical_cols)}): {categorical_cols}")
print(f"Numerical features ({len(numerical_cols)}): {numerical_cols}")

print("\n3. TRAIN-TEST SPLIT:")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Training set: {X_train.shape}")
print(f"Testing set: {X_test.shape}")
print(f"Training churn distribution: {y_train.value_counts()}")
print(f"Testing churn distribution: {y_test.value_counts()}")

print("\n4. CREATING PREPROCESSING PIPELINES:")

# Preprocessing for numerical features
numerical_transformer = Pipeline(steps=[
    ('scaler', StandardScaler())
])

# Preprocessing for categorical features
categorical_transformer = Pipeline(steps=[
    ('onehot', OneHotEncoder(drop='first', sparse_output=False))
])

# Combine preprocessing steps
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numerical_transformer, numerical_cols),
        ('cat', categorical_transformer, categorical_cols)
    ])

print("Preprocessor created successfully!")
print(preprocessor)

print("\n5. FEATURE IMPORTANCE ANALYSIS (Quick Random Forest):")

# Quick RF to see feature importance before detailed modeling
rf_quick = RandomForestClassifier(n_estimators=100, random_state=42)

# Create a temporary pipeline for quick feature importance
temp_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', rf_quick)
])

# Fit the model
temp_pipeline.fit(X_train, y_train)

# Get feature names after one-hot encoding
preprocessor.fit(X_train)
feature_names = (numerical_cols + 
                 list(preprocessor.named_transformers_['cat']
                     .named_steps['onehot']
                     .get_feature_names_out(categorical_cols)))

# Get feature importances
importances = temp_pipeline.named_steps['classifier'].feature_importances_

# Create feature importance DataFrame
feature_importance_df = pd.DataFrame({
    'feature': feature_names,
    'importance': importances
}).sort_values('importance', ascending=False)

print("\nTop 15 Most Important Features:")
print(feature_importance_df.head(15))

# Plot feature importance
plt.figure(figsize=(12, 8))
sns.barplot(data=feature_importance_df.head(15), x='importance', y='feature')
plt.title('Top 15 Feature Importances (Random Forest)')
plt.xlabel('Importance')
plt.tight_layout()
plt.show()

print("\n6. DATA TRANSFORMATION PREVIEW:")

# Fit and transform the training data
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

print(f"Processed training data shape: {X_train_processed.shape}")
print(f"Processed testing data shape: {X_test_processed.shape}")

# Create DataFrame for processed features to verify
processed_columns = feature_names
X_train_processed_df = pd.DataFrame(X_train_processed, columns=processed_columns)

print("\nFirst 5 rows of processed training data:")
print(X_train_processed_df.head())

print("\n7. SAVING PROCESSED DATA AND PREPROCESSOR:")

# Save processed data
np.save('X_train_processed.npy', X_train_processed)
np.save('X_test_processed.npy', X_test_processed)
np.save('y_train.npy', y_train.values)
np.save('y_test.npy', y_test.values)

# Save feature names
pd.Series(feature_names).to_csv('feature_names.csv', index=False)

print("Processed data and feature names saved!")

print("\n=== FEATURE ENGINEERING COMPLETE ===")
print("Key accomplishments:")
print("✓ Created preprocessing pipelines with StandardScaler and OneHotEncoder")
print("✓ Split data into training (80%) and testing (20%) sets with stratification")
print("✓ Analyzed feature importance using Random Forest")
print("✓ Transformed and saved processed data")
print("✓ Prepared for model training with properly scaled and encoded features")

print(f"\nFinal feature dimensions: {X_train_processed.shape[1]} features")
print("Ready for model training and evaluation in the next step!")