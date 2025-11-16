import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import joblib

print("=== STEP 6: PROJECT SUMMARY AND BUSINESS INSIGHTS ===")
print("=== TELECOM CHURN PREDICTOR - FINAL REPORT ===\n")

# Load necessary data and models
best_model = joblib.load('best_churn_model.pkl')
df_clean = pd.read_csv('cleaned_churn_data.csv')

print("1. PROJECT OVERVIEW:")
print("✓ Developed classification models to predict customer churn")
print("✓ Applied feature scaling, encoding, and cross-validation with Scikit-learn pipelines")
print("✓ Achieved 80.6% accuracy with Logistic Regression as the best model")
print("✓ Gained actionable insights for customer retention strategies\n")

print("2. MODEL PERFORMANCE SUMMARY:")
performance_data = {
    'Model': ['Logistic Regression', 'Random Forest', 'Tuned Random Forest'],
    'Accuracy': [0.8055, 0.7899, 0.8013],
    'AUC Score': [0.8424, 0.8285, 0.8436],
    'Cross-Val Score': [0.8025, 0.7904, 0.8033]
}

performance_df = pd.DataFrame(performance_data)
print(performance_df.round(4))

print("\n3. KEY BUSINESS INSIGHTS FROM FEATURE ANALYSIS:")

print("\n🔴 TOP CHURN DRIVERS (Positive Coefficients):")
churn_drivers = [
    ("Fiber Optic Internet Service", "41.9% higher churn rate vs DSL"),
    ("Month-to-Month Contracts", "42.7% churn rate vs 2.8% for 2-year contracts"),
    ("Electronic Check Payment", "45.3% churn rate - highest among payment methods"),
    ("Paperless Billing", "Correlated with higher churn"),
    ("Higher Monthly Charges", "Positive correlation with churn probability")
]

for driver, insight in churn_drivers:
    print(f"   • {driver}: {insight}")

print("\n🟢 TOP RETENTION FACTORS (Negative Coefficients):")
retention_factors = [
    ("Longer Tenure", "Most important retention factor"),
    ("Two-Year Contracts", "Only 2.8% churn rate"),
    ("One-Year Contracts", "11.3% churn rate"),
    ("Online Security Service", "Strong retention effect"),
    ("No Internet Service", "Lower churn rate segment")
]

for factor, insight in retention_factors:
    print(f"   • {factor}: {insight}")

print("\n4. CUSTOMER SEGMENT ANALYSIS:")

# Create some visualizations of key segments
plt.figure(figsize=(15, 10))

# Segment 1: Contract Type Impact
plt.subplot(2, 2, 1)
contract_churn = df_clean.groupby('Contract')['Churn'].mean() * 100
colors = ['red' if x > 30 else 'green' for x in contract_churn]
contract_churn.plot(kind='bar', color=colors)
plt.title('Churn Rate by Contract Type')
plt.ylabel('Churn Rate (%)')
plt.xticks(rotation=45)

# Segment 2: Internet Service Impact
plt.subplot(2, 2, 2)
internet_churn = df_clean.groupby('InternetService')['Churn'].mean() * 100
colors = ['red' if x > 30 else 'green' for x in internet_churn]
internet_churn.plot(kind='bar', color=colors)
plt.title('Churn Rate by Internet Service')
plt.ylabel('Churn Rate (%)')

# Segment 3: Payment Method Impact
plt.subplot(2, 2, 3)
payment_churn = df_clean.groupby('PaymentMethod')['Churn'].mean() * 100
colors = ['red' if x > 30 else 'green' for x in payment_churn]
payment_churn.plot(kind='bar', color=colors)
plt.title('Churn Rate by Payment Method')
plt.ylabel('Churn Rate (%)')
plt.xticks(rotation=45)

# Segment 4: Tenure Distribution by Churn
plt.subplot(2, 2, 4)
plt.hist([df_clean[df_clean['Churn']==0]['tenure'], 
          df_clean[df_clean['Churn']==1]['tenure']], 
         bins=20, label=['No Churn', 'Churn'], alpha=0.7)
plt.title('Tenure Distribution by Churn Status')
plt.xlabel('Tenure (months)')
plt.ylabel('Frequency')
plt.legend()

plt.tight_layout()
plt.show()

print("\n5. ACTIONABLE RECOMMENDATIONS:")

recommendations = [
    ("🎯 TARGETED RETENTION CAMPAIGNS", 
     "Focus on month-to-month contract customers with fiber optic service and electronic check payment"),
    
    ("💡 CONTRACT INCENTIVES", 
     "Develop programs to convert month-to-month customers to 1-year or 2-year contracts"),
    
    ("🔧 SERVICE IMPROVEMENT", 
     "Investigate why fiber optic customers churn more - possibly price or reliability issues"),
    
    ("💰 PAYMENT METHOD OPTIMIZATION", 
     "Encourage automatic payment methods over electronic checks"),
    
    ("🛡️ SERVICE BUNDLING", 
     "Promote online security and tech support services to high-risk customers"),
    
    ("📞 PROACTIVE OUTREACH", 
     "Reach out to customers with short tenure (<12 months) and high monthly charges")
]

for title, description in recommendations:
    print(f"   {title}")
    print(f"   {description}\n")

print("6. MODEL DEPLOYMENT READINESS:")

deployment_info = [
    ("Model File", "best_churn_model.pkl - Ready for deployment"),
    ("Accuracy", "80.6% - Good for business decision support"),
    ("AUC Score", "0.842 - Excellent discrimination capability"),
    ("Business Value", "High - Clear ROI through targeted retention"),
    ("Implementation", "Can be integrated into CRM systems for real-time predictions")
]

for item, status in deployment_info:
    print(f"   ✓ {item}: {status}")

print("\n7. PROJECT TECHNICAL ACHIEVEMENTS:")
achievements = [
    "Successfully built end-to-end ML pipeline from data collection to model deployment",
    "Implemented Scikit-learn pipelines for reproducible preprocessing",
    "Applied cross-validation and hyperparameter tuning for robust models",
    "Achieved interpretable results with Logistic Regression coefficients",
    "Generated actionable business insights from model features"
]

for achievement in achievements:
    print(f"   ✓ {achievement}")

print("\n" + "="*60)
print("CONCLUSION: The Telecom Churn Predictor successfully identifies")
print("at-risk customers with 80.6% accuracy and provides clear")
print("strategic directions for reducing customer churn.")
print("="*60)

# Save this report
with open('project_summary_report.txt', 'w') as f:
    f.write("TELECOM CHURN PREDICTOR - FINAL PROJECT REPORT\n")
    f.write("="*50 + "\n")
    f.write("Best Model: Logistic Regression (80.6% accuracy)\n")
    f.write("Key Business Insights and Recommendations documented above.\n")

print("\n📊 Final report saved as 'project_summary_report.txt'")