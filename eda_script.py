import pandas as pd
import numpy as np

# Load Data
df = pd.read_csv(r'd:\ai-skill\5_heart_2020.csv')

# Clean
df = df.drop_duplicates()
df = df[(df['BMI'] >= 10) & (df['BMI'] <= 80)]
df = df[(df['SleepTime'] >= 1) & (df['SleepTime'] <= 24)]

print("--- 1. Descriptive Stats (Precise) ---")
# BMI
desc_bmi = df['BMI'].describe()
iqr_bmi = desc_bmi['75%'] - desc_bmi['25%']
print(f"BMI: Mean={desc_bmi['mean']:.2f}, Median={desc_bmi['50%']:.2f}, Std={desc_bmi['std']:.2f}, IQR={iqr_bmi:.2f}")

# SleepTime
desc_sleep = df['SleepTime'].describe()
iqr_sleep = desc_sleep['75%'] - desc_sleep['25%']
print(f"SleepTime: Mean={desc_sleep['mean']:.2f}, Median={desc_sleep['50%']:.2f}, Std={desc_sleep['std']:.2f}, IQR={iqr_sleep:.2f}")

print("\n--- 2. Trends (Age) ---")
# Age Trend
age_risk = df.groupby('AgeCategory')['HeartDisease'].apply(lambda x: (x == 'Yes').mean() * 100)
print("Heart Disease Risk by Age (%):")
print(age_risk)

print("\n--- 3. Correlation (Binary proxy) ---")
# Quick proxy correlation
df['Target'] = (df['HeartDisease'] == 'Yes').astype(int)
df['DiffWalking_Bin'] = (df['DiffWalking'] == 'Yes').astype(int)
df['Stroke_Bin'] = (df['Stroke'] == 'Yes').astype(int)
df['Smoking_Bin'] = (df['Smoking'] == 'Yes').astype(int)

print("Correlation with HeartDisease:")
print(f"DiffWalking: {df['Target'].corr(df['DiffWalking_Bin']):.4f}")
print(f"Stroke: {df['Target'].corr(df['Stroke_Bin']):.4f}")
print(f"Smoking: {df['Target'].corr(df['Smoking_Bin']):.4f}")
