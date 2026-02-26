# ❤️ Heart Disease Prediction Dashboard

Professional ML-powered medical analysis system with interactive dashboard.

## 🎯 Project Overview

Build a machine learning model to predict heart disease risk using the UCI Heart Disease dataset. Features both an interactive dashboard and Python script for analysis.

## ✨ Features

- 🎨 Professional interactive dashboard with modern UI
- 🤖 Multiple ML models (Logistic Regression, Decision Tree, Random Forest)
- 📊 Comprehensive EDA with interactive visualizations
- 📈 Model evaluation (Accuracy, ROC-AUC, Confusion Matrix)
- 🎯 Real-time predictions with confidence gauges
- 🔍 Feature importance analysis
- 🚨 Smart alerts and health recommendations

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Get Dataset

**Option A:** Download from [Kaggle Heart Disease Dataset](https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset) and save as `heart.csv`

**Option B:** Generate sample data
```bash
python generate_sample_data.py
```

### 3. Launch Dashboard
```bash
streamlit run dashboard.py
```

The dashboard will open at `http://localhost:8501`

## 📊 Dashboard Tabs

1. **📊 Overview** - Dataset statistics and key metrics
2. **🔍 EDA** - Exploratory data analysis with interactive charts
3. **🤖 Models** - Train and compare multiple ML models
4. **📈 Performance** - Detailed evaluation metrics and visualizations
5. **🎯 Prediction** - Real-time risk prediction with recommendations

## 🐍 Python Script (Alternative)

For batch processing and automated reports:
```bash
python heart_disease_prediction.py
```

Generates:
- 10 visualization files (PNG)
- Comprehensive project report (TXT)

## 📁 Project Structure

```
heart-disease-prediction/
├── dashboard.py                    # Interactive dashboard ⭐
├── heart_disease_prediction.py    # Python script
├── generate_sample_data.py        # Sample data generator
├── requirements.txt                # Dependencies
├── README.md                       # Documentation
├── run_dashboard.bat              # Windows launcher
├── run_dashboard.sh               # Linux/Mac launcher
└── heart.csv                      # Dataset (download separately)
```

## 🎓 Skills Demonstrated

✅ Binary classification
✅ Medical data understanding and interpretation
✅ Model evaluation using ROC-AUC and confusion matrix
✅ Feature importance analysis
✅ Interactive dashboard development
✅ Professional data visualization

## � Expected Performance

| Model | Accuracy | ROC-AUC |
|-------|----------|---------|
| Logistic Regression | 75-85% | 0.80-0.88 |
| Decision Tree | 70-80% | 0.75-0.85 |
| Random Forest | 80-90% | 0.85-0.92 |

## 🛠️ Technologies

- Python 3.8+
- Streamlit (Dashboard)
- Plotly (Interactive charts)
- Scikit-learn (ML models)
- Pandas, NumPy (Data processing)

## 🔧 Troubleshooting

### Dashboard won't start?
```bash
pip install --upgrade streamlit
streamlit run dashboard.py
```

### JavaScript errors in browser?
- Press `Ctrl + F5` to hard refresh
- Clear browser cache
- Try: `streamlit cache clear`

### Port already in use?
```bash
streamlit run dashboard.py --server.port 8502
```

### Can't find dataset?
```bash
python generate_sample_data.py
```

## ⚠️ Disclaimer

This tool is for **educational purposes only**. Always consult qualified healthcare professionals for medical advice and diagnosis.

## 📝 Requirements

- Python 3.8 or higher
- 4GB RAM minimum (8GB recommended)
- Modern web browser
- 500MB free disk space

## 🎉 Getting Started

1. Install dependencies: `pip install -r requirements.txt`
2. Generate sample data: `python generate_sample_data.py`
3. Launch dashboard: `streamlit run dashboard.py`
4. Upload data and explore!

---

**Made with ❤️ for healthcare and education**
