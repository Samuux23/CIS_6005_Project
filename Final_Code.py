"""
FINAL CODE - COMPREHENSIVE PERSONALITY CLASSIFICATION PIPELINE
================================================================

This file combines all training steps from:
1. step_by_step_ml_pipeline.py - Initial model training
2. hyperparameter_optimization.py - Basic hyperparameter tuning  
3. comprehensive_hyperparameter_optimization.py - Advanced optimization

Complete workflow:
- Data loading and exploration
- Data preprocessing and feature engineering
- Multiple model training and comparison
- Comprehensive hyperparameter optimization
- Model selection and evaluation
- Final model training and saving

Author: ML Engineer
Date: 2024
"""

# ============================================================================
# SECTION 1: IMPORTS AND DEPENDENCIES
# ============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import (
    train_test_split, StratifiedKFold, cross_val_score, 
    GridSearchCV, RandomizedSearchCV
)
from sklearn.preprocessing import (
    StandardScaler, OneHotEncoder, LabelEncoder, 
    RobustScaler, MinMaxScaler
)
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier, 
    ExtraTreesClassifier, VotingClassifier
)
from sklearn.linear_model import (
    LogisticRegression, RidgeClassifier, SGDClassifier
)
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score, f1_score, classification_report, 
    confusion_matrix, roc_auc_score, precision_recall_curve
)
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectKBest, f_classif, RFE
import xgboost as xgb
import lightgbm as lgb
import catboost as cb
import optuna
from optuna.samplers import TPESampler
from optuna.pruners import MedianPruner
import warnings
import joblib
import shap
from imblearn.over_sampling import SMOTE, ADASYN
from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import Pipeline as ImbPipeline
import time
from datetime import datetime
import json
import os

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
np.random.seed(42)
optuna.logging.set_verbosity(optuna.logging.WARNING)

# ============================================================================
# SECTION 2: DATA LOADING AND EXPLORATION
# ============================================================================

class DataLoader:
    """Handles data loading, exploration, and initial analysis"""
    
    def __init__(self):
        self.train_data = None
        self.test_data = None
        self.X = None
        self.y = None
        self.label_encoder = None
        
    def load_data(self):
        """Load training and test datasets"""
        print("=== LOADING DATASETS ===")
        
        try:
            # Load training data
            self.train_data = pd.read_csv('train.csv')
            print(f"✓ Training data loaded: {self.train_data.shape}")
            
            # Load test data
            self.test_data = pd.read_csv('test.csv')
            print(f"✓ Test data loaded: {self.test_data.shape}")
            
            return True
        except FileNotFoundError as e:
            print(f"❌ Error loading data: {e}")
            return False
    
    def explore_data(self):
        """Perform comprehensive data exploration"""
        print("\n=== DATA EXPLORATION ===")
        
        # Basic info
        print("Training Data Info:")
        print(f"  Shape: {self.train_data.shape}")
        print(f"  Columns: {list(self.train_data.columns)}")
        print(f"  Data types:\n{self.train_data.dtypes}")
        
        # Missing values analysis
        print("\nMissing Values Analysis:")
        missing_train = self.train_data.isnull().sum()
        missing_test = self.test_data.isnull().sum()
        
        for col in self.train_data.columns:
            train_missing = missing_train[col]
            test_missing = missing_test[col]
            if train_missing > 0 or test_missing > 0:
                print(f"  {col}: Train={train_missing}, Test={test_missing}")
        
        # Target variable analysis
        print("\nTarget Variable Analysis:")
        target_counts = self.train_data['Personality'].value_counts()
        for personality, count in target_counts.items():
            percentage = count / len(self.train_data) * 100
            print(f"  {personality}: {count} ({percentage:.1f}%)")
        
        # Feature analysis
        print("\nFeature Analysis:")
        numerical_features = self.train_data.select_dtypes(include=[np.number]).columns.tolist()
        categorical_features = self.train_data.select_dtypes(include=['object']).columns.tolist()
        
        print(f"  Numerical features ({len(numerical_features)}): {numerical_features}")
        print(f"  Categorical features ({len(categorical_features)}): {categorical_features}")
        
        # Statistical summary
        print("\nNumerical Features Summary:")
        print(self.train_data[numerical_features].describe())
        
        return numerical_features, categorical_features
    
    def prepare_data(self):
        """Prepare data for modeling"""
        print("\n=== DATA PREPARATION ===")
        
        # Separate features and target
        self.X = self.train_data.drop(['id', 'Personality'], axis=1)
        self.y = self.train_data['Personality']
        
        # Encode target variable
        self.label_encoder = LabelEncoder()
        y_encoded = self.label_encoder.fit_transform(self.y)
        
        print(f"✓ Features shape: {self.X.shape}")
        print(f"✓ Target shape: {self.y.shape}")
        print(f"✓ Target encoding: {dict(zip(self.label_encoder.classes_, range(len(self.label_encoder.classes_))))}")
        
        return self.X, y_encoded

# ============================================================================
# SECTION 3: FEATURE ENGINEERING AND PREPROCESSING
# ============================================================================

class FeatureEngineer:
    """Handles feature engineering and preprocessing"""
    
    def __init__(self, numerical_features, categorical_features):
        self.numerical_features = numerical_features
        self.categorical_features = categorical_features
        self.preprocessor = None
        
    def create_preprocessing_pipeline(self):
        """Create comprehensive preprocessing pipeline"""
        print("\n=== CREATING PREPROCESSING PIPELINE ===")
        
        # Numerical features preprocessing
        numerical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])
        
        # Categorical features preprocessing
        categorical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore'))
        ])
        
        # Combine transformers
        self.preprocessor = ColumnTransformer(
            transformers=[
                ('num', numerical_transformer, self.numerical_features),
                ('cat', categorical_transformer, self.categorical_features)
            ],
            remainder='passthrough'
        )
        
        print("✓ Preprocessing pipeline created")
        return self.preprocessor
    
    def create_advanced_preprocessing_pipeline(self):
        """Create advanced preprocessing with multiple options"""
        print("\n=== CREATING ADVANCED PREPROCESSING PIPELINE ===")
        
        # Multiple numerical transformers
        numerical_robust = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', RobustScaler())
        ])
        
        numerical_standard = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])
        
        numerical_minmax = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', MinMaxScaler())
        ])
        
        # Categorical transformer with advanced options
        categorical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore'))
        ])
        
        # Advanced preprocessor
        self.advanced_preprocessor = ColumnTransformer(
            transformers=[
                ('num_robust', numerical_robust, self.numerical_features),
                ('cat', categorical_transformer, self.categorical_features)
            ],
            remainder='passthrough'
        )
        
        print("✓ Advanced preprocessing pipeline created")
        return self.advanced_preprocessor

# ============================================================================
# SECTION 4: MODEL DEFINITIONS AND CONFIGURATIONS
# ============================================================================

class ModelDefinitions:
    """Defines all models and their hyperparameter spaces"""
    
    def __init__(self):
        self.models = {}
        self.hyperparameter_spaces = {}
        
    def define_models(self):
        """Define all models to be tested"""
        print("\n=== DEFINING MODELS ===")
        
        # Traditional ML models
        self.models = {
            'logistic_regression': LogisticRegression(random_state=42),
            'random_forest': RandomForestClassifier(random_state=42),
            'gradient_boosting': GradientBoostingClassifier(random_state=42),
            'extra_trees': ExtraTreesClassifier(random_state=42),
            'svm': SVC(random_state=42, probability=True),
            'knn': KNeighborsClassifier(),
            'naive_bayes': GaussianNB(),
            'decision_tree': DecisionTreeClassifier(random_state=42),
            'mlp': MLPClassifier(random_state=42, max_iter=1000),
            
            # Advanced models
            'xgboost': xgb.XGBClassifier(random_state=42),
            'lightgbm': lgb.LGBMClassifier(random_state=42, verbose=-1),
            'catboost': cb.CatBoostClassifier(random_state=42, verbose=False)
        }
        
        print(f"✓ {len(self.models)} models defined")
        return self.models
    
    def define_hyperparameter_spaces(self):
        """Define hyperparameter search spaces for each model"""
        print("\n=== DEFINING HYPERPARAMETER SPACES ===")
        
        self.hyperparameter_spaces = {
            'logistic_regression': {
                'C': [0.001, 0.01, 0.1, 1, 10, 100],
                'penalty': ['l1', 'l2'],
                'solver': ['liblinear', 'saga']
            },
            
            'random_forest': {
                'n_estimators': [50, 100, 200, 300],
                'max_depth': [None, 10, 20, 30],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4],
                'max_features': ['sqrt', 'log2', None]
            },
            
            'gradient_boosting': {
                'n_estimators': [50, 100, 200, 300],
                'learning_rate': [0.01, 0.05, 0.1, 0.2],
                'max_depth': [3, 5, 7, 9],
                'min_samples_split': [2, 5, 10],
                'subsample': [0.8, 0.9, 1.0]
            },
            
            'xgboost': {
                'n_estimators': [50, 100, 200, 300],
                'max_depth': [3, 5, 7, 9],
                'learning_rate': [0.01, 0.05, 0.1, 0.2],
                'subsample': [0.8, 0.9, 1.0],
                'colsample_bytree': [0.8, 0.9, 1.0],
                'reg_alpha': [0, 0.1, 1],
                'reg_lambda': [0, 0.1, 1]
            },
            
            'lightgbm': {
                'n_estimators': [50, 100, 200, 300],
                'max_depth': [3, 5, 7, 9],
                'learning_rate': [0.01, 0.05, 0.1, 0.2],
                'num_leaves': [31, 50, 100],
                'subsample': [0.8, 0.9, 1.0],
                'colsample_bytree': [0.8, 0.9, 1.0]
            },
            
            'catboost': {
                'iterations': [50, 100, 200, 300],
                'depth': [3, 5, 7, 9],
                'learning_rate': [0.01, 0.05, 0.1, 0.2],
                'l2_leaf_reg': [1, 3, 5, 7],
                'border_count': [32, 64, 128]
            }
        }
        
        print(f"✓ Hyperparameter spaces defined for {len(self.hyperparameter_spaces)} models")
        return self.hyperparameter_spaces

# ============================================================================
# SECTION 5: HYPERPARAMETER OPTIMIZATION
# ============================================================================

class HyperparameterOptimizer:
    """Handles hyperparameter optimization using Optuna"""
    
    def __init__(self, n_trials=50, cv_folds=5, random_state=42):
        self.n_trials = n_trials
        self.cv_folds = cv_folds
        self.random_state = random_state
        self.studies = {}
        self.best_params = {}
        self.best_scores = {}
        
    def optimize_model(self, model_name, model, X, y, param_space):
        """Optimize hyperparameters for a specific model"""
        print(f"\n=== OPTIMIZING {model_name.upper()} ===")
        
        def objective(trial):
            # Sample hyperparameters
            params = {}
            for param_name, param_values in param_space.items():
                if isinstance(param_values, list):
                    if isinstance(param_values[0], int):
                        params[param_name] = trial.suggest_int(param_name, min(param_values), max(param_values))
                    elif isinstance(param_values[0], float):
                        params[param_name] = trial.suggest_float(param_name, min(param_values), max(param_values))
                    else:
                        params[param_name] = trial.suggest_categorical(param_name, param_values)
                else:
                    params[param_name] = param_values
            
            # Create model with sampled parameters
            model_instance = model.__class__(**params, random_state=self.random_state)
            
            # Create pipeline
            pipeline = Pipeline([
                ('preprocessor', self.preprocessor),
                ('classifier', model_instance)
            ])
            
            # Cross-validation
            cv_scores = cross_val_score(
                pipeline, X, y, 
                cv=StratifiedKFold(n_splits=self.cv_folds, shuffle=True, random_state=self.random_state),
                scoring='accuracy',
                n_jobs=-1
            )
            
            return cv_scores.mean()
        
        # Create study
        study = optuna.create_study(
            direction='maximize',
            sampler=TPESampler(seed=self.random_state),
            pruner=MedianPruner()
        )
        
        # Optimize
        study.optimize(objective, n_trials=self.n_trials, show_progress_bar=True)
        
        # Store results
        self.studies[model_name] = study
        self.best_params[model_name] = study.best_params
        self.best_scores[model_name] = study.best_value
        
        print(f"✓ {model_name} optimized")
        print(f"  Best score: {study.best_value:.4f}")
        print(f"  Best params: {study.best_params}")
        
        return study
    
    def optimize_all_models(self, models, hyperparameter_spaces, X, y, preprocessor):
        """Optimize all models"""
        print("\n=== OPTIMIZING ALL MODELS ===")
        
        self.preprocessor = preprocessor
        
        for model_name in models.keys():
            if model_name in hyperparameter_spaces:
                self.optimize_model(
                    model_name, 
                    models[model_name], 
                    X, y, 
                    hyperparameter_spaces[model_name]
                )
        
        return self.studies, self.best_params, self.best_scores

# ============================================================================
# SECTION 6: MODEL TRAINING AND EVALUATION
# ============================================================================

class ModelTrainer:
    """Handles model training and evaluation"""
    
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.trained_models = {}
        self.evaluation_results = {}
        
    def train_models(self, models, best_params, X, y, preprocessor):
        """Train all models with best parameters"""
        print("\n=== TRAINING MODELS ===")
        
        # Split data
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=self.random_state, stratify=y
        )
        
        for model_name, model in models.items():
            print(f"\nTraining {model_name}...")
            
            # Get best parameters
            if model_name in best_params:
                params = best_params[model_name]
            else:
                params = {}
            
            # Create model with best parameters
            model_instance = model.__class__(**params, random_state=self.random_state)
            
            # Create pipeline
            pipeline = Pipeline([
                ('preprocessor', preprocessor),
                ('classifier', model_instance)
            ])
            
            # Train model
            pipeline.fit(X_train, y_train)
            
            # Evaluate
            y_pred = pipeline.predict(X_val)
            accuracy = accuracy_score(y_val, y_pred)
            f1 = f1_score(y_val, y_pred, average='weighted')
            
            # Store results
            self.trained_models[model_name] = pipeline
            self.evaluation_results[model_name] = {
                'accuracy': accuracy,
                'f1_score': f1,
                'predictions': y_pred,
                'true_values': y_val
            }
            
            print(f"✓ {model_name} trained - Accuracy: {accuracy:.4f}, F1: {f1:.4f}")
        
        return self.trained_models, self.evaluation_results
    
    def select_best_model(self):
        """Select the best performing model"""
        print("\n=== SELECTING BEST MODEL ===")
        
        # Find best model by accuracy
        best_model_name = max(
            self.evaluation_results.keys(),
            key=lambda x: self.evaluation_results[x]['accuracy']
        )
        
        best_model = self.trained_models[best_model_name]
        best_accuracy = self.evaluation_results[best_model_name]['accuracy']
        
        print(f"✓ Best model: {best_model_name}")
        print(f"  Accuracy: {best_accuracy:.4f}")
        
        return best_model_name, best_model, best_accuracy

# ============================================================================
# SECTION 7: FEATURE IMPORTANCE AND ANALYSIS
# ============================================================================

class FeatureAnalyzer:
    """Analyzes feature importance and model interpretability"""
    
    def __init__(self):
        self.feature_importance = {}
        self.shap_values = {}
        
    def analyze_feature_importance(self, models, X, preprocessor):
        """Analyze feature importance for all models"""
        print("\n=== ANALYZING FEATURE IMPORTANCE ===")
        
        # Get feature names after preprocessing
        X_transformed = preprocessor.fit_transform(X)
        feature_names = preprocessor.get_feature_names_out()
        
        for model_name, model in models.items():
            print(f"\nAnalyzing {model_name}...")
            
            # Get feature importance if available
            if hasattr(model.named_steps['classifier'], 'feature_importances_'):
                importance = model.named_steps['classifier'].feature_importances_
                self.feature_importance[model_name] = dict(zip(feature_names, importance))
                
                # Sort by importance
                sorted_importance = sorted(
                    self.feature_importance[model_name].items(),
                    key=lambda x: x[1],
                    reverse=True
                )
                
                print(f"Top 5 features for {model_name}:")
                for feature, imp in sorted_importance[:5]:
                    print(f"  {feature}: {imp:.4f}")
        
        return self.feature_importance
    
    def create_shap_analysis(self, best_model, X_sample):
        """Create SHAP analysis for model interpretability"""
        print("\n=== CREATING SHAP ANALYSIS ===")
        
        try:
            # Create SHAP explainer
            explainer = shap.TreeExplainer(best_model.named_steps['classifier'])
            
            # Get SHAP values
            X_transformed = best_model.named_steps['preprocessor'].transform(X_sample)
            shap_values = explainer.shap_values(X_transformed)
            
            self.shap_values = shap_values
            
            print("✓ SHAP analysis completed")
            return shap_values
            
        except Exception as e:
            print(f"⚠️ SHAP analysis failed: {e}")
            return None

# ============================================================================
# SECTION 8: MODEL SAVING AND DEPLOYMENT
# ============================================================================

class ModelSaver:
    """Handles model saving and deployment preparation"""
    
    def __init__(self):
        self.saved_files = []
        
    def save_model_and_components(self, best_model, label_encoder, feature_names, 
                                 best_params, evaluation_results, output_dir='.'):
        """Save all model components for deployment"""
        print("\n=== SAVING MODEL AND COMPONENTS ===")
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Save best model
        model_path = os.path.join(output_dir, 'best_comprehensive_model.pkl')
        joblib.dump(best_model, model_path)
        self.saved_files.append(model_path)
        print(f"✓ Model saved: {model_path}")
        
        # Save preprocessor
        preprocessor_path = os.path.join(output_dir, 'preprocessor_comprehensive.pkl')
        joblib.dump(best_model.named_steps['preprocessor'], preprocessor_path)
        self.saved_files.append(preprocessor_path)
        print(f"✓ Preprocessor saved: {preprocessor_path}")
        
        # Save label encoder
        encoder_path = os.path.join(output_dir, 'label_encoder_comprehensive.pkl')
        joblib.dump(label_encoder, encoder_path)
        self.saved_files.append(encoder_path)
        print(f"✓ Label encoder saved: {encoder_path}")
        
        # Save feature names
        feature_names_path = os.path.join(output_dir, 'feature_names_comprehensive.pkl')
        joblib.dump(feature_names, feature_names_path)
        self.saved_files.append(feature_names_path)
        print(f"✓ Feature names saved: {feature_names_path}")
        
        # Save best parameters
        params_path = os.path.join(output_dir, 'best_params_comprehensive.pkl')
        joblib.dump(best_params, params_path)
        self.saved_files.append(params_path)
        print(f"✓ Best parameters saved: {params_path}")
        
        # Save evaluation results
        results_path = os.path.join(output_dir, 'evaluation_results_comprehensive.json')
        with open(results_path, 'w') as f:
            json.dump(evaluation_results, f, indent=2, default=str)
        self.saved_files.append(results_path)
        print(f"✓ Evaluation results saved: {results_path}")
        
        return self.saved_files
    
    def create_model_config(self, best_model_name, best_accuracy, model_info):
        """Create model configuration file"""
        print("\n=== CREATING MODEL CONFIGURATION ===")
        
        config = {
            'model_name': best_model_name,
            'accuracy': best_accuracy,
            'created_date': datetime.now().isoformat(),
            'model_info': model_info
        }
        
        config_path = 'best_model_config.json'
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)
        
        self.saved_files.append(config_path)
        print(f"✓ Model configuration saved: {config_path}")
        
        return config

# ============================================================================
# SECTION 9: VISUALIZATION AND REPORTING
# ============================================================================

class Visualizer:
    """Creates comprehensive visualizations and reports"""
    
    def __init__(self):
        self.figures = {}
        
    def create_comprehensive_visualizations(self, evaluation_results, feature_importance, 
                                          X, y, best_model_name):
        """Create comprehensive visualizations"""
        print("\n=== CREATING VISUALIZATIONS ===")
        
        # Set style
        plt.style.use('seaborn-v0_8')
        
        # 1. Model Performance Comparison
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Model Performance Analysis', fontsize=16, fontweight='bold')
        
        # Accuracy comparison
        models = list(evaluation_results.keys())
        accuracies = [evaluation_results[model]['accuracy'] for model in models]
        f1_scores = [evaluation_results[model]['f1_score'] for model in models]
        
        axes[0, 0].bar(models, accuracies, color='skyblue', alpha=0.7)
        axes[0, 0].set_title('Model Accuracy Comparison')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # F1 score comparison
        axes[0, 1].bar(models, f1_scores, color='lightcoral', alpha=0.7)
        axes[0, 1].set_title('Model F1 Score Comparison')
        axes[0, 1].set_ylabel('F1 Score')
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        # Confusion matrix for best model
        best_results = evaluation_results[best_model_name]
        cm = confusion_matrix(best_results['true_values'], best_results['predictions'])
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[1, 0])
        axes[1, 0].set_title(f'Confusion Matrix - {best_model_name}')
        axes[1, 0].set_xlabel('Predicted')
        axes[1, 0].set_ylabel('Actual')
        
        # Feature importance for best model
        if best_model_name in feature_importance:
            best_importance = feature_importance[best_model_name]
            top_features = dict(sorted(best_importance.items(), key=lambda x: x[1], reverse=True)[:10])
            
            axes[1, 1].barh(list(top_features.keys()), list(top_features.values()), color='lightgreen', alpha=0.7)
            axes[1, 1].set_title(f'Top 10 Feature Importance - {best_model_name}')
            axes[1, 1].set_xlabel('Importance')
        
        plt.tight_layout()
        plt.savefig('comprehensive_model_analysis.png', dpi=300, bbox_inches='tight')
        self.figures['comprehensive_analysis'] = 'comprehensive_model_analysis.png'
        print("✓ Comprehensive analysis plot saved")
        
        # 2. Data Distribution Plots
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Data Distribution Analysis', fontsize=16, fontweight='bold')
        
        numerical_cols = X.select_dtypes(include=[np.number]).columns[:6]
        
        for i, col in enumerate(numerical_cols):
            row = i // 3
            col_idx = i % 3
            
            axes[row, col_idx].hist(X[col], bins=30, alpha=0.7, color='steelblue')
            axes[row, col_idx].set_title(f'Distribution of {col}')
            axes[row, col_idx].set_xlabel(col)
            axes[row, col_idx].set_ylabel('Frequency')
        
        plt.tight_layout()
        plt.savefig('data_distribution_analysis.png', dpi=300, bbox_inches='tight')
        self.figures['data_distribution'] = 'data_distribution_analysis.png'
        print("✓ Data distribution plot saved")
        
        return self.figures

# ============================================================================
# SECTION 10: MAIN EXECUTION FUNCTION
# ============================================================================

def main():
    """Main execution function that orchestrates the entire pipeline"""
    print("🚀 STARTING COMPREHENSIVE PERSONALITY CLASSIFICATION PIPELINE")
    print("=" * 70)
    
    start_time = time.time()
    
    # Step 1: Load and explore data
    print("\n📊 STEP 1: DATA LOADING AND EXPLORATION")
    data_loader = DataLoader()
    
    if not data_loader.load_data():
        print("❌ Failed to load data. Exiting.")
        return
    
    numerical_features, categorical_features = data_loader.explore_data()
    X, y = data_loader.prepare_data()
    
    # Step 2: Feature engineering and preprocessing
    print("\n🔧 STEP 2: FEATURE ENGINEERING AND PREPROCESSING")
    feature_engineer = FeatureEngineer(numerical_features, categorical_features)
    preprocessor = feature_engineer.create_preprocessing_pipeline()
    
    # Step 3: Define models and hyperparameter spaces
    print("\n🤖 STEP 3: MODEL DEFINITIONS")
    model_definitions = ModelDefinitions()
    models = model_definitions.define_models()
    hyperparameter_spaces = model_definitions.define_hyperparameter_spaces()
    
    # Step 4: Hyperparameter optimization
    print("\n⚙️ STEP 4: HYPERPARAMETER OPTIMIZATION")
    optimizer = HyperparameterOptimizer(n_trials=30, cv_folds=5)
    studies, best_params, best_scores = optimizer.optimize_all_models(
        models, hyperparameter_spaces, X, y, preprocessor
    )
    
    # Step 5: Model training and evaluation
    print("\n🎯 STEP 5: MODEL TRAINING AND EVALUATION")
    trainer = ModelTrainer()
    trained_models, evaluation_results = trainer.train_models(
        models, best_params, X, y, preprocessor
    )
    
    # Step 6: Select best model
    best_model_name, best_model, best_accuracy = trainer.select_best_model()
    
    # Step 7: Feature importance analysis
    print("\n📈 STEP 7: FEATURE IMPORTANCE ANALYSIS")
    analyzer = FeatureAnalyzer()
    feature_importance = analyzer.analyze_feature_importance(trained_models, X, preprocessor)
    
    # Step 8: Create visualizations
    print("\n📊 STEP 8: CREATING VISUALIZATIONS")
    visualizer = Visualizer()
    figures = visualizer.create_comprehensive_visualizations(
        evaluation_results, feature_importance, X, y, best_model_name
    )
    
    # Step 9: Save model and components
    print("\n💾 STEP 9: SAVING MODEL AND COMPONENTS")
    saver = ModelSaver()
    saved_files = saver.save_model_and_components(
        best_model, data_loader.label_encoder, 
        preprocessor.get_feature_names_out(),
        best_params, evaluation_results
    )
    
    # Step 10: Create final report
    print("\n📋 STEP 10: CREATING FINAL REPORT")
    config = saver.create_model_config(best_model_name, best_accuracy, {
        'total_models_tested': len(models),
        'best_model_type': type(best_model.named_steps['classifier']).__name__,
        'feature_count': len(preprocessor.get_feature_names_out()),
        'training_samples': len(X)
    })
    
    # Final summary
    end_time = time.time()
    total_time = end_time - start_time
    
    print("\n" + "=" * 70)
    print("🎉 PIPELINE COMPLETED SUCCESSFULLY!")
    print("=" * 70)
    print(f"⏱️ Total execution time: {total_time:.2f} seconds")
    print(f"🏆 Best model: {best_model_name}")
    print(f"📊 Best accuracy: {best_accuracy:.4f}")
    print(f"💾 Files saved: {len(saved_files)}")
    print(f"📈 Visualizations created: {len(figures)}")
    print("\n📁 Saved files:")
    for file in saved_files:
        print(f"  ✓ {file}")
    print("\n📊 Generated visualizations:")
    for name, file in figures.items():
        print(f"  ✓ {file}")
    
    print("\n🚀 Model is ready for deployment!")

# ============================================================================
# SECTION 11: EXECUTION
# ============================================================================

if __name__ == "__main__":
    # Run the complete pipeline
    main() 