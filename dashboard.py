"""
Professional Heart Disease Prediction Dashboard
Interactive web-based dashboard with modern UI and visualizations
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_curve, roc_auc_score
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Heart Disease Prediction Dashboard",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for professional styling
st.markdown("""
    <style>
    .main {
        background-color: #f5f7fa;
    }
    .stAlert {
        border-radius: 10px;
        padding: 15px;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 20px;
        border-radius: 15px;
        color: white;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .success-card {
        background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        padding: 20px;
        border-radius: 15px;
        color: white;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .warning-card {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        padding: 20px;
        border-radius: 15px;
        color: white;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    h1 {
        color: #2c3e50;
        font-weight: 700;
    }
    h2 {
        color: #34495e;
        font-weight: 600;
    }
    h3 {
        color: #7f8c8d;
        font-weight: 500;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 10px 10px 0 0;
        padding: 10px 20px;
        background-color: #e8eaf6;
    }
    .stTabs [aria-selected="true"] {
        background-color: #667eea;
        color: white;
    }
    </style>
""", unsafe_allow_html=True)

class HeartDiseaseDashboard:
    def __init__(self):
        self.df = None
        self.models = {}
        self.results = {}
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.scaler = StandardScaler()
        
    def load_data(self, uploaded_file):
        """Load dataset"""
        try:
            self.df = pd.read_csv(uploaded_file)
            return True
        except Exception as e:
            st.error(f"Error loading data: {str(e)}")
            return False
    
    def clean_data(self):
        """Clean the dataset"""
        # Handle missing values
        if self.df.isnull().sum().sum() > 0:
            numerical_cols = self.df.select_dtypes(include=[np.number]).columns
            for col in numerical_cols:
                if self.df[col].isnull().sum() > 0:
                    self.df[col].fillna(self.df[col].median(), inplace=True)
        
        # Remove duplicates
        self.df.drop_duplicates(inplace=True)
        
        return self.df
    
    def prepare_data(self):
        """Prepare data for training"""
        X = self.df.iloc[:, :-1]
        y = self.df.iloc[:, -1]
        
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)
    
    def train_models(self):
        """Train multiple models"""
        # Logistic Regression
        lr = LogisticRegression(random_state=42, max_iter=1000)
        lr.fit(self.X_train_scaled, self.y_train)
        self.models['Logistic Regression'] = lr
        
        # Decision Tree
        dt = DecisionTreeClassifier(random_state=42, max_depth=5)
        dt.fit(self.X_train_scaled, self.y_train)
        self.models['Decision Tree'] = dt
        
        # Random Forest
        rf = RandomForestClassifier(random_state=42, n_estimators=100, max_depth=10)
        rf.fit(self.X_train_scaled, self.y_train)
        self.models['Random Forest'] = rf
    
    def evaluate_models(self):
        """Evaluate all models"""
        for model_name, model in self.models.items():
            y_pred = model.predict(self.X_test_scaled)
            y_pred_proba = model.predict_proba(self.X_test_scaled)[:, 1]
            
            accuracy = accuracy_score(self.y_test, y_pred)
            roc_auc = roc_auc_score(self.y_test, y_pred_proba)
            cm = confusion_matrix(self.y_test, y_pred)
            
            self.results[model_name] = {
                'accuracy': accuracy,
                'roc_auc': roc_auc,
                'confusion_matrix': cm,
                'y_pred': y_pred,
                'y_pred_proba': y_pred_proba
            }

# Initialize dashboard
@st.cache_resource
def get_dashboard():
    return HeartDiseaseDashboard()

dashboard = get_dashboard()

# Header
st.markdown("""
    <div style='text-align: center; padding: 20px; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
    border-radius: 15px; margin-bottom: 30px;'>
        <h1 style='color: white; margin: 0;'>❤️ Heart Disease Prediction Dashboard</h1>
        <p style='color: white; margin: 10px 0 0 0; font-size: 18px;'>
            Professional ML-Powered Medical Analysis System
        </p>
    </div>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/000000/heart-with-pulse.png", width=80)
    st.title("⚙️ Control Panel")
    
    st.markdown("---")
    
    # File upload
    st.subheader("📁 Data Upload")
    uploaded_file = st.file_uploader(
        "Upload Heart Disease Dataset (CSV)",
        type=['csv'],
        help="Upload the heart.csv file from UCI dataset"
    )
    
    st.markdown("---")
    
    if uploaded_file is not None:
        st.subheader("🎯 Actions")
        
        if st.button("🔄 Load & Process Data", use_container_width=True):
            with st.spinner("Loading data..."):
                if dashboard.load_data(uploaded_file):
                    st.session_state['data_loaded'] = True
                    st.success("✅ Data loaded successfully!")
        
        if st.session_state.get('data_loaded', False):
            if st.button("🧹 Clean Data", use_container_width=True):
                with st.spinner("Cleaning data..."):
                    dashboard.clean_data()
                    st.session_state['data_cleaned'] = True
                    st.success("✅ Data cleaned!")
            
            if st.session_state.get('data_cleaned', False):
                if st.button("🚀 Train Models", use_container_width=True):
                    with st.spinner("Training models..."):
                        dashboard.prepare_data()
                        dashboard.train_models()
                        dashboard.evaluate_models()
                        st.session_state['models_trained'] = True
                        st.success("✅ Models trained!")
                        st.balloons()
    
    st.markdown("---")
    st.info("💡 **Tip**: Upload your dataset and follow the steps in order")

# Main content
if uploaded_file is None:
    # Welcome screen
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown("""
            <div style='text-align: center; padding: 50px; background: white; border-radius: 15px; 
            box-shadow: 0 4px 6px rgba(0,0,0,0.1);'>
                <h2>👋 Welcome to the Dashboard</h2>
                <p style='font-size: 18px; color: #7f8c8d;'>
                    Please upload your heart disease dataset to begin the analysis
                </p>
                <br>
                <p style='font-size: 16px;'>
                    📊 Features:<br>
                    • Interactive Data Exploration<br>
                    • Multiple ML Models<br>
                    • Real-time Predictions<br>
                    • Professional Visualizations
                </p>
            </div>
        """, unsafe_allow_html=True)

elif st.session_state.get('data_loaded', False):
    # Create tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 Overview", 
        "🔍 EDA", 
        "🤖 Models", 
        "📈 Performance",
        "🎯 Prediction"
    ])
    
    # Tab 1: Overview
    with tab1:
        st.header("📊 Dataset Overview")
        
        # Alert box
        st.success("✅ Dataset loaded and ready for analysis!")
        
        # Key metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown(f"""
                <div class='metric-card'>
                    <h3 style='margin: 0; color: white;'>Total Samples</h3>
                    <h1 style='margin: 10px 0; color: white;'>{len(dashboard.df)}</h1>
                </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown(f"""
                <div class='success-card'>
                    <h3 style='margin: 0; color: white;'>Features</h3>
                    <h1 style='margin: 10px 0; color: white;'>{len(dashboard.df.columns)-1}</h1>
                </div>
            """, unsafe_allow_html=True)
        
        with col3:
            disease_count = dashboard.df.iloc[:, -1].sum()
            st.markdown(f"""
                <div class='warning-card'>
                    <h3 style='margin: 0; color: white;'>Disease Cases</h3>
                    <h1 style='margin: 10px 0; color: white;'>{disease_count}</h1>
                </div>
            """, unsafe_allow_html=True)
        
        with col4:
            healthy_count = len(dashboard.df) - disease_count
            st.markdown(f"""
                <div class='metric-card'>
                    <h3 style='margin: 0; color: white;'>Healthy Cases</h3>
                    <h1 style='margin: 10px 0; color: white;'>{healthy_count}</h1>
                </div>
            """, unsafe_allow_html=True)
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        # Data preview
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📋 Data Preview")
            st.dataframe(dashboard.df.head(10), use_container_width=True, height=400)
        
        with col2:
            st.subheader("📊 Statistical Summary")
            st.dataframe(dashboard.df.describe(), use_container_width=True, height=400)

    
    # Tab 2: EDA
    with tab2:
        st.header("🔍 Exploratory Data Analysis")
        
        # Target distribution
        st.subheader("🎯 Target Variable Distribution")
        
        target_col = dashboard.df.columns[-1]
        target_counts = dashboard.df[target_col].value_counts()
        
        fig = go.Figure(data=[
            go.Bar(
                x=['No Disease', 'Disease'],
                y=target_counts.values,
                marker=dict(
                    color=['#11998e', '#f5576c'],
                    line=dict(color='white', width=2)
                ),
                text=target_counts.values,
                textposition='auto',
            )
        ])
        
        fig.update_layout(
            title="Heart Disease Distribution",
            xaxis_title="Category",
            yaxis_title="Count",
            template="plotly_white",
            height=400,
            showlegend=False
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Percentage display
        col1, col2 = st.columns(2)
        with col1:
            no_disease_pct = (target_counts[0] / len(dashboard.df)) * 100
            st.metric("No Disease", f"{no_disease_pct:.1f}%", delta="Healthy")
        with col2:
            disease_pct = (target_counts[1] / len(dashboard.df)) * 100
            st.metric("Disease", f"{disease_pct:.1f}%", delta="At Risk", delta_color="inverse")
        
        st.markdown("---")
        
        # Correlation heatmap
        st.subheader("🔥 Feature Correlation Heatmap")
        
        corr_matrix = dashboard.df.corr()
        
        fig = go.Figure(data=go.Heatmap(
            z=corr_matrix.values,
            x=corr_matrix.columns,
            y=corr_matrix.columns,
            colorscale='RdBu',
            zmid=0,
            text=corr_matrix.values,
            texttemplate='%{text:.2f}',
            textfont={"size": 8},
            colorbar=dict(title="Correlation")
        ))
        
        fig.update_layout(
            title="Feature Correlation Matrix",
            height=600,
            template="plotly_white"
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        st.markdown("---")
        
        # Feature distributions
        st.subheader("📊 Feature Distributions")
        
        # Select feature to visualize
        feature_cols = dashboard.df.columns[:-1].tolist()
        selected_feature = st.selectbox("Select a feature to visualize:", feature_cols)
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Histogram
            fig = px.histogram(
                dashboard.df,
                x=selected_feature,
                color=target_col,
                marginal="box",
                title=f"{selected_feature} Distribution by Target",
                color_discrete_map={0: '#11998e', 1: '#f5576c'},
                labels={target_col: 'Heart Disease'}
            )
            fig.update_layout(template="plotly_white", height=400)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Box plot
            fig = px.box(
                dashboard.df,
                x=target_col,
                y=selected_feature,
                color=target_col,
                title=f"{selected_feature} Box Plot",
                color_discrete_map={0: '#11998e', 1: '#f5576c'},
                labels={target_col: 'Heart Disease'}
            )
            fig.update_layout(template="plotly_white", height=400)
            st.plotly_chart(fig, use_container_width=True)
        
        # All features overview
        st.subheader("📈 All Features Overview")
        
        fig = make_subplots(
            rows=3, cols=4,
            subplot_titles=feature_cols[:12]
        )
        
        for idx, col in enumerate(feature_cols[:12]):
            row = idx // 4 + 1
            col_num = idx % 4 + 1
            
            fig.add_trace(
                go.Histogram(x=dashboard.df[col], name=col, showlegend=False,
                           marker_color='#667eea'),
                row=row, col=col_num
            )
        
        fig.update_layout(height=800, title_text="Feature Distributions Grid", template="plotly_white")
        st.plotly_chart(fig, use_container_width=True)
    
    # Tab 3: Models
    with tab3:
        st.header("🤖 Machine Learning Models")
        
        if not st.session_state.get('models_trained', False):
            st.warning("⚠️ Please train the models first using the sidebar!")
        else:
            st.success("✅ Models trained successfully!")
            
            # Model comparison metrics
            st.subheader("📊 Model Performance Comparison")
            
            comparison_data = []
            for model_name, result in dashboard.results.items():
                comparison_data.append({
                    'Model': model_name,
                    'Accuracy': f"{result['accuracy']:.4f}",
                    'ROC-AUC': f"{result['roc_auc']:.4f}",
                    'Accuracy %': result['accuracy'] * 100,
                    'ROC-AUC %': result['roc_auc'] * 100
                })
            
            comparison_df = pd.DataFrame(comparison_data)
            
            # Display metrics cards
            cols = st.columns(len(dashboard.results))
            for idx, (col, row) in enumerate(zip(cols, comparison_data)):
                with col:
                    st.markdown(f"""
                        <div class='metric-card'>
                            <h3 style='margin: 0; color: white;'>{row['Model']}</h3>
                            <h2 style='margin: 10px 0; color: white;'>{row['Accuracy %']:.2f}%</h2>
                            <p style='margin: 0; color: white;'>Accuracy</p>
                            <h3 style='margin: 10px 0; color: white;'>{row['ROC-AUC %']:.2f}%</h3>
                            <p style='margin: 0; color: white;'>ROC-AUC</p>
                        </div>
                    """, unsafe_allow_html=True)
            
            st.markdown("<br>", unsafe_allow_html=True)
            
            # Bar chart comparison
            col1, col2 = st.columns(2)
            
            with col1:
                fig = go.Figure(data=[
                    go.Bar(
                        x=[d['Model'] for d in comparison_data],
                        y=[d['Accuracy %'] for d in comparison_data],
                        marker=dict(
                            color=['#667eea', '#764ba2', '#f093fb'],
                            line=dict(color='white', width=2)
                        ),
                        text=[f"{d['Accuracy %']:.2f}%" for d in comparison_data],
                        textposition='auto',
                    )
                ])
                fig.update_layout(
                    title="Model Accuracy Comparison",
                    xaxis_title="Model",
                    yaxis_title="Accuracy (%)",
                    template="plotly_white",
                    height=400
                )
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                fig = go.Figure(data=[
                    go.Bar(
                        x=[d['Model'] for d in comparison_data],
                        y=[d['ROC-AUC %'] for d in comparison_data],
                        marker=dict(
                            color=['#11998e', '#38ef7d', '#06beb6'],
                            line=dict(color='white', width=2)
                        ),
                        text=[f"{d['ROC-AUC %']:.2f}%" for d in comparison_data],
                        textposition='auto',
                    )
                ])
                fig.update_layout(
                    title="Model ROC-AUC Comparison",
                    xaxis_title="Model",
                    yaxis_title="ROC-AUC Score (%)",
                    template="plotly_white",
                    height=400
                )
                st.plotly_chart(fig, use_container_width=True)
            
            # Best model alert
            best_model = max(comparison_data, key=lambda x: x['Accuracy %'])
            st.success(f"🏆 Best Model: **{best_model['Model']}** with {best_model['Accuracy %']:.2f}% accuracy!")

    
    # Tab 4: Performance
    with tab4:
        st.header("📈 Model Performance Analysis")
        
        if not st.session_state.get('models_trained', False):
            st.warning("⚠️ Please train the models first using the sidebar!")
        else:
            # Model selector
            selected_model = st.selectbox(
                "Select a model to analyze:",
                list(dashboard.results.keys())
            )
            
            result = dashboard.results[selected_model]
            
            # Performance metrics
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Accuracy", f"{result['accuracy']:.4f}", 
                         delta=f"{result['accuracy']*100:.2f}%")
            
            with col2:
                st.metric("ROC-AUC", f"{result['roc_auc']:.4f}",
                         delta=f"{result['roc_auc']*100:.2f}%")
            
            with col3:
                tn, fp, fn, tp = result['confusion_matrix'].ravel()
                precision = tp / (tp + fp) if (tp + fp) > 0 else 0
                st.metric("Precision", f"{precision:.4f}",
                         delta=f"{precision*100:.2f}%")
            
            with col4:
                recall = tp / (tp + fn) if (tp + fn) > 0 else 0
                st.metric("Recall", f"{recall:.4f}",
                         delta=f"{recall*100:.2f}%")
            
            st.markdown("---")
            
            # Confusion Matrix and ROC Curve
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("🎯 Confusion Matrix")
                
                cm = result['confusion_matrix']
                
                fig = go.Figure(data=go.Heatmap(
                    z=cm,
                    x=['Predicted No Disease', 'Predicted Disease'],
                    y=['Actual No Disease', 'Actual Disease'],
                    text=cm,
                    texttemplate='%{text}',
                    textfont={"size": 20},
                    colorscale='Blues',
                    showscale=True
                ))
                
                fig.update_layout(
                    title=f"Confusion Matrix - {selected_model}",
                    height=400,
                    template="plotly_white"
                )
                
                st.plotly_chart(fig, use_container_width=True)
                
                # Confusion matrix metrics
                st.info(f"""
                    **Confusion Matrix Breakdown:**
                    - True Negatives: {tn}
                    - False Positives: {fp}
                    - False Negatives: {fn}
                    - True Positives: {tp}
                """)
            
            with col2:
                st.subheader("📊 ROC Curve")
                
                fpr, tpr, thresholds = roc_curve(dashboard.y_test, result['y_pred_proba'])
                
                fig = go.Figure()
                
                fig.add_trace(go.Scatter(
                    x=fpr, y=tpr,
                    mode='lines',
                    name=f'ROC Curve (AUC = {result["roc_auc"]:.4f})',
                    line=dict(color='#667eea', width=3)
                ))
                
                fig.add_trace(go.Scatter(
                    x=[0, 1], y=[0, 1],
                    mode='lines',
                    name='Random Classifier',
                    line=dict(color='red', width=2, dash='dash')
                ))
                
                fig.update_layout(
                    title=f"ROC Curve - {selected_model}",
                    xaxis_title="False Positive Rate",
                    yaxis_title="True Positive Rate",
                    height=400,
                    template="plotly_white",
                    hovermode='x'
                )
                
                st.plotly_chart(fig, use_container_width=True)
                
                # ROC-AUC interpretation
                if result['roc_auc'] >= 0.9:
                    st.success(f"🌟 Excellent performance! ROC-AUC: {result['roc_auc']:.4f}")
                elif result['roc_auc'] >= 0.8:
                    st.info(f"✅ Good performance! ROC-AUC: {result['roc_auc']:.4f}")
                else:
                    st.warning(f"⚠️ Fair performance. ROC-AUC: {result['roc_auc']:.4f}")
            
            st.markdown("---")
            
            # Feature Importance
            st.subheader("🎯 Feature Importance Analysis")
            
            feature_names = dashboard.df.columns[:-1].tolist()
            
            if selected_model == 'Logistic Regression':
                model = dashboard.models[selected_model]
                importance = np.abs(model.coef_[0])
            elif selected_model in ['Decision Tree', 'Random Forest']:
                model = dashboard.models[selected_model]
                importance = model.feature_importances_
            
            feature_importance_df = pd.DataFrame({
                'Feature': feature_names,
                'Importance': importance
            }).sort_values('Importance', ascending=True)
            
            fig = go.Figure(go.Bar(
                x=feature_importance_df['Importance'],
                y=feature_importance_df['Feature'],
                orientation='h',
                marker=dict(
                    color=feature_importance_df['Importance'],
                    colorscale='Viridis',
                    showscale=True,
                    colorbar=dict(title="Importance")
                ),
                text=feature_importance_df['Importance'].round(4),
                textposition='auto',
            ))
            
            fig.update_layout(
                title=f"Feature Importance - {selected_model}",
                xaxis_title="Importance Score",
                yaxis_title="Features",
                height=500,
                template="plotly_white"
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Top features alert
            top_features = feature_importance_df.tail(3)
            st.info(f"""
                **Top 3 Most Important Features:**
                1. {top_features.iloc[-1]['Feature']}: {top_features.iloc[-1]['Importance']:.4f}
                2. {top_features.iloc[-2]['Feature']}: {top_features.iloc[-2]['Importance']:.4f}
                3. {top_features.iloc[-3]['Feature']}: {top_features.iloc[-3]['Importance']:.4f}
            """)
            
            # Classification Report
            st.subheader("📋 Detailed Classification Report")
            
            report = classification_report(dashboard.y_test, result['y_pred'], output_dict=True)
            report_df = pd.DataFrame(report).transpose()
            
            st.dataframe(
                report_df.style.background_gradient(cmap='RdYlGn', subset=['precision', 'recall', 'f1-score']),
                use_container_width=True
            )
    
    # Tab 5: Prediction
    with tab5:
        st.header("🎯 Make Predictions")
        
        if not st.session_state.get('models_trained', False):
            st.warning("⚠️ Please train the models first using the sidebar!")
        else:
            st.info("💡 Enter patient data below to predict heart disease risk")
            
            # Select model for prediction
            prediction_model = st.selectbox(
                "Select model for prediction:",
                list(dashboard.models.keys()),
                key='prediction_model'
            )
            
            st.markdown("---")
            
            # Input form
            st.subheader("📝 Patient Information")
            
            feature_names = dashboard.df.columns[:-1].tolist()
            
            # Create input fields dynamically
            cols = st.columns(3)
            input_data = {}
            
            for idx, feature in enumerate(feature_names):
                col_idx = idx % 3
                with cols[col_idx]:
                    min_val = float(dashboard.df[feature].min())
                    max_val = float(dashboard.df[feature].max())
                    mean_val = float(dashboard.df[feature].mean())
                    
                    input_data[feature] = st.number_input(
                        f"{feature}",
                        min_value=min_val,
                        max_value=max_val,
                        value=mean_val,
                        help=f"Range: {min_val:.2f} - {max_val:.2f}"
                    )
            
            st.markdown("---")
            
            # Predict button
            if st.button("🔮 Predict Heart Disease Risk", use_container_width=True, type="primary"):
                with st.spinner("Analyzing patient data..."):
                    # Prepare input
                    input_df = pd.DataFrame([input_data])
                    input_scaled = dashboard.scaler.transform(input_df)
                    
                    # Make prediction
                    model = dashboard.models[prediction_model]
                    prediction = model.predict(input_scaled)[0]
                    prediction_proba = model.predict_proba(input_scaled)[0]
                    
                    # Display results
                    st.markdown("<br>", unsafe_allow_html=True)
                    
                    col1, col2, col3 = st.columns([1, 2, 1])
                    
                    with col2:
                        if prediction == 1:
                            st.markdown("""
                                <div class='warning-card' style='text-align: center;'>
                                    <h1 style='margin: 0; color: white;'>⚠️ HIGH RISK</h1>
                                    <h3 style='margin: 10px 0; color: white;'>Heart Disease Detected</h3>
                                    <p style='margin: 0; color: white; font-size: 18px;'>
                                        Please consult a healthcare professional immediately
                                    </p>
                                </div>
                            """, unsafe_allow_html=True)
                        else:
                            st.markdown("""
                                <div class='success-card' style='text-align: center;'>
                                    <h1 style='margin: 0; color: white;'>✅ LOW RISK</h1>
                                    <h3 style='margin: 10px 0; color: white;'>No Heart Disease Detected</h3>
                                    <p style='margin: 0; color: white; font-size: 18px;'>
                                        Continue maintaining a healthy lifestyle
                                    </p>
                                </div>
                            """, unsafe_allow_html=True)
                    
                    st.markdown("<br>", unsafe_allow_html=True)
                    
                    # Probability gauge
                    st.subheader("📊 Prediction Confidence")
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        fig = go.Figure(go.Indicator(
                            mode="gauge+number+delta",
                            value=prediction_proba[0] * 100,
                            domain={'x': [0, 1], 'y': [0, 1]},
                            title={'text': "No Disease Probability", 'font': {'size': 20}},
                            delta={'reference': 50, 'increasing': {'color': "green"}},
                            gauge={
                                'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
                                'bar': {'color': "#11998e"},
                                'bgcolor': "white",
                                'borderwidth': 2,
                                'bordercolor': "gray",
                                'steps': [
                                    {'range': [0, 50], 'color': '#ffcccc'},
                                    {'range': [50, 75], 'color': '#ffffcc'},
                                    {'range': [75, 100], 'color': '#ccffcc'}
                                ],
                                'threshold': {
                                    'line': {'color': "red", 'width': 4},
                                    'thickness': 0.75,
                                    'value': 90
                                }
                            }
                        ))
                        fig.update_layout(height=300)
                        st.plotly_chart(fig, use_container_width=True)
                    
                    with col2:
                        fig = go.Figure(go.Indicator(
                            mode="gauge+number+delta",
                            value=prediction_proba[1] * 100,
                            domain={'x': [0, 1], 'y': [0, 1]},
                            title={'text': "Disease Probability", 'font': {'size': 20}},
                            delta={'reference': 50, 'increasing': {'color': "red"}},
                            gauge={
                                'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
                                'bar': {'color': "#f5576c"},
                                'bgcolor': "white",
                                'borderwidth': 2,
                                'bordercolor': "gray",
                                'steps': [
                                    {'range': [0, 25], 'color': '#ccffcc'},
                                    {'range': [25, 50], 'color': '#ffffcc'},
                                    {'range': [50, 100], 'color': '#ffcccc'}
                                ],
                                'threshold': {
                                    'line': {'color': "red", 'width': 4},
                                    'thickness': 0.75,
                                    'value': 90
                                }
                            }
                        ))
                        fig.update_layout(height=300)
                        st.plotly_chart(fig, use_container_width=True)
                    
                    # Detailed probabilities
                    st.subheader("📈 Detailed Analysis")
                    
                    prob_df = pd.DataFrame({
                        'Class': ['No Disease', 'Disease'],
                        'Probability': [prediction_proba[0], prediction_proba[1]],
                        'Percentage': [f"{prediction_proba[0]*100:.2f}%", f"{prediction_proba[1]*100:.2f}%"]
                    })
                    
                    st.dataframe(prob_df, use_container_width=True, hide_index=True)
                    
                    # Recommendations
                    st.markdown("---")
                    st.subheader("💡 Recommendations")
                    
                    if prediction == 1:
                        st.error("""
                            **⚠️ Important Actions:**
                            - Schedule an appointment with a cardiologist immediately
                            - Get comprehensive cardiac tests done
                            - Monitor blood pressure and cholesterol regularly
                            - Adopt a heart-healthy diet
                            - Engage in regular physical activity (as advised by doctor)
                            - Manage stress levels
                            - Quit smoking and limit alcohol consumption
                        """)
                    else:
                        st.success("""
                            **✅ Preventive Measures:**
                            - Continue regular health check-ups
                            - Maintain a balanced diet rich in fruits and vegetables
                            - Exercise regularly (at least 30 minutes daily)
                            - Keep stress levels under control
                            - Avoid smoking and excessive alcohol
                            - Monitor your health metrics periodically
                        """)

# Footer
st.markdown("---")
st.markdown("""
    <div style='text-align: center; padding: 20px; color: #7f8c8d;'>
        <p>❤️ Heart Disease Prediction Dashboard | Built with Streamlit & Plotly</p>
        <p>⚠️ Disclaimer: This tool is for educational purposes only. Always consult healthcare professionals for medical advice.</p>
    </div>
""", unsafe_allow_html=True)
