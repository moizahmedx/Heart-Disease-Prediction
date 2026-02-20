"""
Heart Disease Prediction Project
Objective: Build a model to predict whether a person is at risk of heart disease
Dataset: Heart Disease UCI Dataset
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_curve, roc_auc_score
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (10, 6)

class HeartDiseasePredictor:
    def __init__(self, data_path):
        """Initialize the predictor with dataset path"""
        self.data_path = data_path
        self.df = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.scaler = StandardScaler()
        self.models = {}
        
    def load_data(self):
        """Load the heart disease dataset"""
        print("=" * 60)
        print("LOADING DATASET")
        print("=" * 60)
        self.df = pd.read_csv(self.data_path)
        print(f"Dataset loaded successfully!")
        print(f"Shape: {self.df.shape}")
        print(f"\nFirst few rows:")
        print(self.df.head())
        return self.df
    
    def clean_data(self):
        """Clean the dataset - handle missing values"""
        print("\n" + "=" * 60)
        print("DATA CLEANING")
        print("=" * 60)
        
        # Check for missing values
        missing_values = self.df.isnull().sum()
        print(f"\nMissing values per column:")
        print(missing_values[missing_values > 0] if missing_values.sum() > 0 else "No missing values found!")
        
        # Handle missing values if any
        if self.df.isnull().sum().sum() > 0:
            print("\nHandling missing values...")
            # Fill numerical columns with median
            numerical_cols = self.df.select_dtypes(include=[np.number]).columns
            for col in numerical_cols:
                if self.df[col].isnull().sum() > 0:
                    self.df[col].fillna(self.df[col].median(), inplace=True)
            print("Missing values handled successfully!")
        
        # Check for duplicates
        duplicates = self.df.duplicated().sum()
        print(f"\nDuplicate rows: {duplicates}")
        if duplicates > 0:
            self.df.drop_duplicates(inplace=True)
            print("Duplicates removed!")
        
        print(f"\nCleaned dataset shape: {self.df.shape}")
        return self.df
    
    def exploratory_data_analysis(self):
        """Perform comprehensive EDA"""
        print("\n" + "=" * 60)
        print("EXPLORATORY DATA ANALYSIS")
        print("=" * 60)
        
        # Basic statistics
        print("\nDataset Info:")
        print(self.df.info())
        
        print("\nStatistical Summary:")
        print(self.df.describe())
        
        # Target variable distribution
        target_col = self.df.columns[-1]
        print(f"\nTarget Variable Distribution ({target_col}):")
        print(self.df[target_col].value_counts())
        
        # Visualizations
        self._create_eda_visualizations()
        
    def _create_eda_visualizations(self):
        """Create EDA visualizations"""
        target_col = self.df.columns[-1]
        
        # 1. Target distribution
        plt.figure(figsize=(8, 6))
        self.df[target_col].value_counts().plot(kind='bar', color=['green', 'red'])
        plt.title('Heart Disease Distribution', fontsize=14, fontweight='bold')
        plt.xlabel('Heart Disease (0=No, 1=Yes)')
        plt.ylabel('Count')
        plt.xticks(rotation=0)
        plt.tight_layout()
        plt.savefig('target_distribution.png', dpi=300, bbox_inches='tight')
        print("\n✓ Saved: target_distribution.png")
        plt.close()
        
        # 2. Correlation heatmap
        plt.figure(figsize=(12, 10))
        correlation_matrix = self.df.corr()
        sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
                    center=0, square=True, linewidths=1)
        plt.title('Feature Correlation Heatmap', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig('correlation_heatmap.png', dpi=300, bbox_inches='tight')
        print("✓ Saved: correlation_heatmap.png")
        plt.close()
        
        # 3. Feature distributions
        numerical_cols = self.df.select_dtypes(include=[np.number]).columns
        n_cols = len(numerical_cols)
        n_rows = (n_cols + 2) // 3
        
        fig, axes = plt.subplots(n_rows, 3, figsize=(15, n_rows * 4))
        axes = axes.flatten()
        
        for idx, col in enumerate(numerical_cols):
            axes[idx].hist(self.df[col], bins=30, color='skyblue', edgecolor='black')
            axes[idx].set_title(f'{col} Distribution')
            axes[idx].set_xlabel(col)
            axes[idx].set_ylabel('Frequency')
        
        # Hide extra subplots
        for idx in range(len(numerical_cols), len(axes)):
            axes[idx].axis('off')
        
        plt.tight_layout()
        plt.savefig('feature_distributions.png', dpi=300, bbox_inches='tight')
        print("✓ Saved: feature_distributions.png")
        plt.close()

    def prepare_data(self, test_size=0.2, random_state=42):
        """Prepare data for training"""
        print("\n" + "=" * 60)
        print("DATA PREPARATION")
        print("=" * 60)
        
        # Separate features and target
        X = self.df.iloc[:, :-1]
        y = self.df.iloc[:, -1]
        
        print(f"\nFeatures shape: {X.shape}")
        print(f"Target shape: {y.shape}")
        
        # Split data
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        print(f"\nTraining set size: {self.X_train.shape[0]}")
        print(f"Testing set size: {self.X_test.shape[0]}")
        
        # Scale features
        self.X_train = self.scaler.fit_transform(self.X_train)
        self.X_test = self.scaler.transform(self.X_test)
        
        print("\n✓ Data scaled using StandardScaler")
        
    def train_models(self):
        """Train classification models"""
        print("\n" + "=" * 60)
        print("MODEL TRAINING")
        print("=" * 60)
        
        # Logistic Regression
        print("\n1. Training Logistic Regression...")
        lr_model = LogisticRegression(random_state=42, max_iter=1000)
        lr_model.fit(self.X_train, self.y_train)
        self.models['Logistic Regression'] = lr_model
        print("✓ Logistic Regression trained successfully!")
        
        # Decision Tree
        print("\n2. Training Decision Tree...")
        dt_model = DecisionTreeClassifier(random_state=42, max_depth=5)
        dt_model.fit(self.X_train, self.y_train)
        self.models['Decision Tree'] = dt_model
        print("✓ Decision Tree trained successfully!")
        
    def evaluate_models(self):
        """Evaluate models using multiple metrics"""
        print("\n" + "=" * 60)
        print("MODEL EVALUATION")
        print("=" * 60)
        
        results = {}
        
        for model_name, model in self.models.items():
            print(f"\n{'=' * 60}")
            print(f"{model_name.upper()}")
            print(f"{'=' * 60}")
            
            # Predictions
            y_pred = model.predict(self.X_test)
            y_pred_proba = model.predict_proba(self.X_test)[:, 1]
            
            # Accuracy
            accuracy = accuracy_score(self.y_test, y_pred)
            print(f"\nAccuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
            
            # Classification Report
            print("\nClassification Report:")
            print(classification_report(self.y_test, y_pred))
            
            # Confusion Matrix
            cm = confusion_matrix(self.y_test, y_pred)
            print("\nConfusion Matrix:")
            print(cm)
            
            # ROC-AUC Score
            roc_auc = roc_auc_score(self.y_test, y_pred_proba)
            print(f"\nROC-AUC Score: {roc_auc:.4f}")
            
            # Store results
            results[model_name] = {
                'accuracy': accuracy,
                'roc_auc': roc_auc,
                'confusion_matrix': cm,
                'y_pred': y_pred,
                'y_pred_proba': y_pred_proba
            }
            
            # Create visualizations
            self._plot_confusion_matrix(cm, model_name)
            self._plot_roc_curve(self.y_test, y_pred_proba, model_name, roc_auc)
        
        # Compare models
        self._compare_models(results)
        
        return results
    
    def _plot_confusion_matrix(self, cm, model_name):
        """Plot confusion matrix"""
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=['No Disease', 'Disease'],
                    yticklabels=['No Disease', 'Disease'])
        plt.title(f'Confusion Matrix - {model_name}', fontsize=14, fontweight='bold')
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        plt.tight_layout()
        filename = f'confusion_matrix_{model_name.lower().replace(" ", "_")}.png'
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {filename}")
        plt.close()
    
    def _plot_roc_curve(self, y_true, y_pred_proba, model_name, roc_auc):
        """Plot ROC curve"""
        fpr, tpr, thresholds = roc_curve(y_true, y_pred_proba)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                 label=f'ROC curve (AUC = {roc_auc:.4f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'ROC Curve - {model_name}', fontsize=14, fontweight='bold')
        plt.legend(loc="lower right")
        plt.grid(alpha=0.3)
        plt.tight_layout()
        filename = f'roc_curve_{model_name.lower().replace(" ", "_")}.png'
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {filename}")
        plt.close()
    
    def _compare_models(self, results):
        """Compare model performance"""
        print("\n" + "=" * 60)
        print("MODEL COMPARISON")
        print("=" * 60)
        
        comparison_df = pd.DataFrame({
            'Model': list(results.keys()),
            'Accuracy': [results[m]['accuracy'] for m in results.keys()],
            'ROC-AUC': [results[m]['roc_auc'] for m in results.keys()]
        })
        
        print("\n", comparison_df.to_string(index=False))
        
        # Visualization
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Accuracy comparison
        axes[0].bar(comparison_df['Model'], comparison_df['Accuracy'], color=['skyblue', 'lightcoral'])
        axes[0].set_title('Model Accuracy Comparison', fontweight='bold')
        axes[0].set_ylabel('Accuracy')
        axes[0].set_ylim([0, 1])
        axes[0].grid(axis='y', alpha=0.3)
        
        # ROC-AUC comparison
        axes[1].bar(comparison_df['Model'], comparison_df['ROC-AUC'], color=['lightgreen', 'lightyellow'])
        axes[1].set_title('Model ROC-AUC Comparison', fontweight='bold')
        axes[1].set_ylabel('ROC-AUC Score')
        axes[1].set_ylim([0, 1])
        axes[1].grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('model_comparison.png', dpi=300, bbox_inches='tight')
        print("\n✓ Saved: model_comparison.png")
        plt.close()

    def analyze_feature_importance(self):
        """Analyze and visualize feature importance"""
        print("\n" + "=" * 60)
        print("FEATURE IMPORTANCE ANALYSIS")
        print("=" * 60)
        
        feature_names = self.df.columns[:-1].tolist()
        
        # Logistic Regression coefficients
        if 'Logistic Regression' in self.models:
            lr_model = self.models['Logistic Regression']
            lr_importance = np.abs(lr_model.coef_[0])
            
            print("\nLogistic Regression - Feature Importance (Absolute Coefficients):")
            lr_feature_importance = pd.DataFrame({
                'Feature': feature_names,
                'Importance': lr_importance
            }).sort_values('Importance', ascending=False)
            print(lr_feature_importance.to_string(index=False))
            
            # Plot
            plt.figure(figsize=(10, 6))
            plt.barh(lr_feature_importance['Feature'], lr_feature_importance['Importance'], color='steelblue')
            plt.xlabel('Absolute Coefficient Value')
            plt.title('Feature Importance - Logistic Regression', fontsize=14, fontweight='bold')
            plt.gca().invert_yaxis()
            plt.tight_layout()
            plt.savefig('feature_importance_logistic_regression.png', dpi=300, bbox_inches='tight')
            print("\n✓ Saved: feature_importance_logistic_regression.png")
            plt.close()
        
        # Decision Tree feature importance
        if 'Decision Tree' in self.models:
            dt_model = self.models['Decision Tree']
            dt_importance = dt_model.feature_importances_
            
            print("\nDecision Tree - Feature Importance:")
            dt_feature_importance = pd.DataFrame({
                'Feature': feature_names,
                'Importance': dt_importance
            }).sort_values('Importance', ascending=False)
            print(dt_feature_importance.to_string(index=False))
            
            # Plot
            plt.figure(figsize=(10, 6))
            plt.barh(dt_feature_importance['Feature'], dt_feature_importance['Importance'], color='coral')
            plt.xlabel('Importance Score')
            plt.title('Feature Importance - Decision Tree', fontsize=14, fontweight='bold')
            plt.gca().invert_yaxis()
            plt.tight_layout()
            plt.savefig('feature_importance_decision_tree.png', dpi=300, bbox_inches='tight')
            print("✓ Saved: feature_importance_decision_tree.png")
            plt.close()
        
        print("\n" + "=" * 60)
        print("KEY INSIGHTS")
        print("=" * 60)
        print("\nTop 5 Most Important Features:")
        if 'Decision Tree' in self.models:
            top_features = dt_feature_importance.head(5)
            for idx, row in top_features.iterrows():
                print(f"  • {row['Feature']}: {row['Importance']:.4f}")
    
    def generate_report(self, results):
        """Generate a comprehensive report"""
        print("\n" + "=" * 60)
        print("GENERATING FINAL REPORT")
        print("=" * 60)
        
        report = []
        report.append("=" * 80)
        report.append("HEART DISEASE PREDICTION - PROJECT REPORT")
        report.append("=" * 80)
        report.append("\n1. PROJECT OBJECTIVE")
        report.append("-" * 80)
        report.append("Build a model to predict whether a person is at risk of heart disease")
        report.append("based on their health data using the Heart Disease UCI Dataset.")
        
        report.append("\n2. DATASET INFORMATION")
        report.append("-" * 80)
        report.append(f"Total samples: {len(self.df)}")
        report.append(f"Total features: {len(self.df.columns) - 1}")
        report.append(f"Target variable: {self.df.columns[-1]}")
        
        report.append("\n3. DATA CLEANING")
        report.append("-" * 80)
        report.append("✓ Checked for missing values")
        report.append("✓ Handled duplicates")
        report.append("✓ Dataset cleaned successfully")
        
        report.append("\n4. EXPLORATORY DATA ANALYSIS")
        report.append("-" * 80)
        report.append("✓ Analyzed target variable distribution")
        report.append("✓ Created correlation heatmap")
        report.append("✓ Visualized feature distributions")
        
        report.append("\n5. MODEL TRAINING")
        report.append("-" * 80)
        report.append("✓ Logistic Regression")
        report.append("✓ Decision Tree Classifier")
        
        report.append("\n6. MODEL EVALUATION RESULTS")
        report.append("-" * 80)
        for model_name, result in results.items():
            report.append(f"\n{model_name}:")
            report.append(f"  • Accuracy: {result['accuracy']:.4f} ({result['accuracy']*100:.2f}%)")
            report.append(f"  • ROC-AUC Score: {result['roc_auc']:.4f}")
        
        report.append("\n7. EVALUATION METRICS USED")
        report.append("-" * 80)
        report.append("✓ Accuracy Score")
        report.append("✓ ROC Curve and AUC Score")
        report.append("✓ Confusion Matrix")
        report.append("✓ Classification Report (Precision, Recall, F1-Score)")
        
        report.append("\n8. FEATURE IMPORTANCE")
        report.append("-" * 80)
        report.append("✓ Analyzed feature importance for both models")
        report.append("✓ Identified key features affecting heart disease prediction")
        
        report.append("\n9. GENERATED VISUALIZATIONS")
        report.append("-" * 80)
        report.append("✓ target_distribution.png")
        report.append("✓ correlation_heatmap.png")
        report.append("✓ feature_distributions.png")
        report.append("✓ confusion_matrix_logistic_regression.png")
        report.append("✓ confusion_matrix_decision_tree.png")
        report.append("✓ roc_curve_logistic_regression.png")
        report.append("✓ roc_curve_decision_tree.png")
        report.append("✓ model_comparison.png")
        report.append("✓ feature_importance_logistic_regression.png")
        report.append("✓ feature_importance_decision_tree.png")
        
        report.append("\n10. SKILLS DEMONSTRATED")
        report.append("-" * 80)
        report.append("✓ Binary classification")
        report.append("✓ Medical data understanding and interpretation")
        report.append("✓ Model evaluation using ROC-AUC and confusion matrix")
        report.append("✓ Feature importance analysis")
        
        report.append("\n" + "=" * 80)
        report.append("PROJECT COMPLETED SUCCESSFULLY!")
        report.append("=" * 80)
        
        report_text = "\n".join(report)
        
        # Save report
        with open('project_report.txt', 'w') as f:
            f.write(report_text)
        
        print(report_text)
        print("\n✓ Saved: project_report.txt")


def main():
    """Main execution function"""
    print("\n" + "=" * 80)
    print(" " * 20 + "HEART DISEASE PREDICTION PROJECT")
    print("=" * 80)
    
    # Initialize predictor
    data_path = 'heart.csv'  # Update this path to your dataset location
    predictor = HeartDiseasePredictor(data_path)
    
    # Execute pipeline
    predictor.load_data()
    predictor.clean_data()
    predictor.exploratory_data_analysis()
    predictor.prepare_data()
    predictor.train_models()
    results = predictor.evaluate_models()
    predictor.analyze_feature_importance()
    predictor.generate_report(results)
    
    print("\n" + "=" * 80)
    print("All tasks completed! Check the generated files for detailed results.")
    print("=" * 80)


if __name__ == "__main__":
    main()
