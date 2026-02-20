# Heart Disease Prediction Project

## Objective
Build a machine learning model to predict whether a person is at risk of heart disease based on their health data.

## Dataset
Heart Disease UCI Dataset (available on Kaggle)
- Download from: https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset
- Save as `heart.csv` in the project directory

## 🎯 Two Ways to Use This Project

### 1. Interactive Dashboard (Recommended)
Professional web-based dashboard with modern UI, real-time predictions, and interactive visualizations.

### 2. Python Script
Command-line based analysis with automated report generation.

## Project Features

### 1. Data Cleaning
- Handle missing values automatically
- Remove duplicate entries
- Validate data integrity

### 2. Exploratory Data Analysis (EDA)
- Target variable distribution analysis
- Correlation heatmap visualization
- Feature distribution plots
- Statistical summary

### 3. Model Training
Two classification models are trained:
- **Logistic Regression**: Linear model for binary classification
- **Decision Tree Classifier**: Non-linear model with interpretable rules

### 4. Model Evaluation
Comprehensive evaluation using:
- **Accuracy Score**: Overall prediction accuracy
- **ROC Curve**: Receiver Operating Characteristic curve
- **ROC-AUC Score**: Area Under the ROC Curve
- **Confusion Matrix**: True/False Positives and Negatives
- **Classification Report**: Precision, Recall, F1-Score

### 5. Feature Importance Analysis
- Identifies key features affecting heart disease prediction
- Visualizes feature importance for both models
- Provides insights into medical factors

## Installation

1. Install required packages:
```bash
pip install -r requirements.txt
```

2. Download the Heart Disease UCI dataset from Kaggle and save it as `heart.csv`

## Usage

### Option 1: Interactive Dashboard (Recommended) 🎨

Run the professional dashboard with modern UI:

**Windows:**
```bash
run_dashboard.bat
```

**Linux/Mac:**
```bash
chmod +x run_dashboard.sh
./run_dashboard.sh
```

**Or directly:**
```bash
streamlit run dashboard.py
```

The dashboard will open in your browser at `http://localhost:8501`

#### Dashboard Features:
- 📊 **Overview Tab**: Dataset statistics and key metrics with professional cards
- 🔍 **EDA Tab**: Interactive visualizations, correlation heatmaps, feature distributions
- 🤖 **Models Tab**: Train and compare multiple ML models (Logistic Regression, Decision Tree, Random Forest)
- 📈 **Performance Tab**: Detailed model evaluation with ROC curves, confusion matrices, feature importance
- 🎯 **Prediction Tab**: Real-time predictions with confidence gauges and recommendations

#### Dashboard Highlights:
✨ Modern gradient UI with professional styling
✨ Real-time interactive charts using Plotly
✨ Color-coded alerts and notifications
✨ Animated metrics and progress indicators
✨ Confidence gauges for predictions
✨ Comprehensive health recommendations
✨ Model comparison visualizations
✨ Feature importance analysis

### Option 2: Python Script 🐍

Run the complete analysis pipeline:
```bash
python heart_disease_prediction.py
```

## Output Files

The script generates the following files:

### Visualizations
1. `target_distribution.png` - Distribution of heart disease cases
2. `correlation_heatmap.png` - Feature correlation matrix
3. `feature_distributions.png` - Distribution of all features
4. `confusion_matrix_logistic_regression.png` - Confusion matrix for Logistic Regression
5. `confusion_matrix_decision_tree.png` - Confusion matrix for Decision Tree
6. `roc_curve_logistic_regression.png` - ROC curve for Logistic Regression
7. `roc_curve_decision_tree.png` - ROC curve for Decision Tree
8. `model_comparison.png` - Side-by-side model performance comparison
9. `feature_importance_logistic_regression.png` - Feature importance (Logistic Regression)
10. `feature_importance_decision_tree.png` - Feature importance (Decision Tree)

### Reports
- `project_report.txt` - Comprehensive project summary

## Skills Demonstrated

✓ **Binary Classification**: Predicting two classes (disease/no disease)

✓ **Medical Data Understanding**: Interpreting health-related features

✓ **Model Evaluation**: Using ROC-AUC and confusion matrix

✓ **Feature Importance Analysis**: Identifying key predictive factors

## Project Structure

```
heart-disease-prediction/
│
├── dashboard.py                    # Interactive Streamlit dashboard ⭐
├── heart_disease_prediction.py    # Python script for analysis
├── requirements.txt                # Python dependencies
├── README.md                       # Project documentation
├── run_dashboard.bat              # Windows launcher
├── run_dashboard.sh               # Linux/Mac launcher
├── heart.csv                      # Dataset (download separately)
│
└── Generated outputs (from script):
    ├── *.png                      # Visualization files
    └── project_report.txt         # Final report
```

## Model Performance Metrics

The models are evaluated using:
- **Accuracy**: Percentage of correct predictions
- **ROC-AUC**: Model's ability to distinguish between classes (0-1 scale)
- **Confusion Matrix**: Breakdown of prediction types
- **Precision**: Accuracy of positive predictions
- **Recall**: Coverage of actual positive cases
- **F1-Score**: Harmonic mean of precision and recall

## Key Features Analyzed

The model analyzes various health indicators including:
- Age
- Sex
- Chest pain type
- Resting blood pressure
- Cholesterol levels
- Fasting blood sugar
- Resting ECG results
- Maximum heart rate
- Exercise-induced angina
- ST depression
- Slope of peak exercise ST segment
- Number of major vessels
- Thalassemia

## Notes

- **Dashboard**: Recommended for interactive exploration and real-time predictions
- **Script**: Best for batch processing and automated report generation
- Ensure the dataset file is named `heart.csv` and placed in the same directory
- All visualizations are saved automatically (script mode)
- The dashboard provides real-time interactive visualizations
- Feature scaling is applied using StandardScaler
- Models use stratified train-test split for balanced evaluation

## Screenshots & Features

### Dashboard Interface:
1. **Professional Header**: Gradient design with project branding
2. **Sidebar Control Panel**: Easy navigation and action buttons
3. **Overview Tab**: Key metrics displayed in colorful cards
4. **EDA Tab**: Interactive Plotly charts with hover effects
5. **Models Tab**: Real-time model training and comparison
6. **Performance Tab**: Detailed metrics with confusion matrices and ROC curves
7. **Prediction Tab**: Patient data input with confidence gauges and health recommendations

### Alert System:
- ✅ Success alerts for completed actions
- ⚠️ Warning alerts for high-risk predictions
- 💡 Info alerts for helpful tips
- 🏆 Achievement alerts for best models

## License

This project is for educational purposes.
