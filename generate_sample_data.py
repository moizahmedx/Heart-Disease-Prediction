"""
Generate Sample Heart Disease Data for Testing
Use this if you want to test the dashboard without downloading the full dataset
"""

import pandas as pd
import numpy as np

def generate_sample_data(n_samples=300):
    """Generate synthetic heart disease data for testing"""
    
    np.random.seed(42)
    
    # Generate features
    data = {
        'age': np.random.randint(29, 78, n_samples),
        'sex': np.random.randint(0, 2, n_samples),
        'cp': np.random.randint(0, 4, n_samples),  # chest pain type
        'trestbps': np.random.randint(94, 200, n_samples),  # resting blood pressure
        'chol': np.random.randint(126, 564, n_samples),  # cholesterol
        'fbs': np.random.randint(0, 2, n_samples),  # fasting blood sugar
        'restecg': np.random.randint(0, 3, n_samples),  # resting ECG
        'thalach': np.random.randint(71, 202, n_samples),  # max heart rate
        'exang': np.random.randint(0, 2, n_samples),  # exercise induced angina
        'oldpeak': np.random.uniform(0, 6.2, n_samples).round(1),  # ST depression
        'slope': np.random.randint(0, 3, n_samples),  # slope of peak exercise
        'ca': np.random.randint(0, 5, n_samples),  # number of major vessels
        'thal': np.random.randint(0, 4, n_samples),  # thalassemia
    }
    
    df = pd.DataFrame(data)
    
    # Generate target based on some logic (simplified)
    # Higher risk factors increase probability of disease
    risk_score = (
        (df['age'] > 55).astype(int) * 0.3 +
        (df['sex'] == 1).astype(int) * 0.2 +
        (df['cp'] > 0).astype(int) * 0.3 +
        (df['trestbps'] > 140).astype(int) * 0.2 +
        (df['chol'] > 240).astype(int) * 0.2 +
        (df['thalach'] < 120).astype(int) * 0.3 +
        (df['exang'] == 1).astype(int) * 0.3 +
        (df['oldpeak'] > 2).astype(int) * 0.2 +
        np.random.uniform(0, 0.3, n_samples)  # Add randomness
    )
    
    # Convert risk score to binary target
    df['target'] = (risk_score > 1.2).astype(int)
    
    return df

if __name__ == "__main__":
    print("=" * 60)
    print("Generating Sample Heart Disease Data")
    print("=" * 60)
    
    # Generate data
    df = generate_sample_data(300)
    
    # Save to CSV
    df.to_csv('heart.csv', index=False)
    
    print(f"\n✅ Generated {len(df)} samples")
    print(f"✅ Saved to 'heart.csv'")
    print(f"\nDataset Info:")
    print(f"  - Total samples: {len(df)}")
    print(f"  - Features: {len(df.columns) - 1}")
    print(f"  - Disease cases: {df['target'].sum()}")
    print(f"  - Healthy cases: {len(df) - df['target'].sum()}")
    print(f"\nFirst few rows:")
    print(df.head())
    print("\n" + "=" * 60)
    print("You can now use this file with the dashboard!")
    print("Run: streamlit run dashboard.py")
    print("=" * 60)
