# ============================================================================
# COMPLETE PERSONALITY CLASSIFICATION PIPELINE FOR GOOGLE COLAB
# ============================================================================

# --- 1. MOUNT GOOGLE DRIVE & INSTALL DEPENDENCIES ---
from google.colab import drive
drive.mount('/content/drive')

# Install required packages
!pip install category_encoders optuna shap imbalanced-learn xgboost lightgbm catboost --quiet

# --- 2. IMPORTS ---
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Scikit-learn imports
from sklearn.model_selection import (
    train_test_split, cross_val_score, StratifiedKFold, 
    GridSearchCV, RandomizedSearchCV
)
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier, 
    ExtraTreesClassifier, VotingClassifier
)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, roc_auc_score
)
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectKBest, f_classif

# Advanced libraries
import category_encoders as ce
from imblearn.over_sampling import SMOTE, ADASYN
from imblearn.under_sampling import RandomUnderSampler
import optuna
import joblib
import shap

# Gradient boosting libraries
import xgboost as xgb
import lightgbm as lgb
import catboost as cb

# Visualization
%matplotlib inline
plt.style.use('seaborn-v0_8')

# Set random seeds
np.random.seed(42)
optuna.logging.set_verbosity(optuna.logging.WARNING)

print("✅ All imports completed successfully!")

# --- 3. DATA UPLOAD & LOADING ---
print("\n" + "="*50)
print("📁 STEP 1: DATA UPLOAD & LOADING")
print("="*50)

# Option A: Upload files via Colab widget
from google.colab import files
print("Please upload your CSV files (train.csv, test.csv, sample_submission.csv)")
uploaded = files.upload()

# Read uploaded data
train = pd.read_csv('train.csv')
test = pd.read_csv('test.csv')
sample_submission = pd.read_csv('sample_submission.csv')

print(f"✅ Training data loaded: {train.shape}")
print(f"✅ Test data loaded: {test.shape}")
print(f"✅ Sample submission loaded: {sample_submission.shape}")

# --- 4. EXPLORATORY DATA ANALYSIS (EDA) ---
print("\n" + "="*50)
print("📊 STEP 2: EXPLORATORY DATA ANALYSIS")
print("="*50)

# 4.1 Basic Information
print("\n📋 Basic Information:")
print(f"Training data shape: {train.shape}")
print(f"Test data shape: {test.shape}")
print("\nTraining data info:")
print(train.info())
print("\nMissing values in training data:")
print(train.isnull().sum())

# 4.2 Target Distribution
print("\n🎯 Target Variable Analysis:")
personality_counts = train['Personality'].value_counts()
print(personality_counts)
print(f"Imbalance ratio (max/min): {personality_counts.max()/personality_counts.min():.2f}")

plt.figure(figsize=(8, 6))
sns.countplot(x='Personality', data=train, palette='viridis')
plt.title('Distribution of Personality Classes', fontsize=14, fontweight='bold')
plt.xlabel('Personality Type')
plt.ylabel('Count')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# 4.3 Numerical Features Analysis
num_cols = train.select_dtypes(include=[np.number]).columns
print(f"\n📈 Numerical features ({len(num_cols)}): {list(num_cols)}")

# Histograms for numerical features
n = len(num_cols)
n_cols = 3
n_rows = int(np.ceil(n / n_cols))

plt.figure(figsize=(n_cols * 5, n_rows * 4))
for i, col in enumerate(num_cols, 1):
    ax = plt.subplot(n_rows, n_cols, i)
    ax.hist(train[col].dropna(), bins=30, edgecolor='k', alpha=0.7, color='steelblue')
    ax.set_title(f'Distribution of {col}', fontsize=10)
    ax.set_xlabel(col)
    ax.set_ylabel('Frequency')
plt.tight_layout()
plt.show()

# 4.4 Correlation Analysis
print("\n🔗 Correlation Analysis:")
corr = train[num_cols].corr()
plt.figure(figsize=(12, 10))
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, cmap='coolwarm', fmt='.2f', 
            square=True, linewidths=0.5)
plt.title('Correlation Matrix of Numerical Features', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()

# 4.5 Box Plots for Outlier Detection
print("\n📦 Outlier Detection with Box Plots:")
n_cols = 4
n_rows = (n + n_cols - 1) // n_cols

fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols*4, n_rows*3))
axes = axes.flatten()

flierprops = dict(marker='o', markerfacecolor='red', markersize=4, linestyle='none', alpha=0.7)

for ax, col in zip(axes, num_cols):
    sns.boxplot(x=train[col], ax=ax, color='skyblue', width=0.6, flierprops=flierprops)
    ax.set_title(col, fontsize=10)
    ax.tick_params(labelsize=8)

for ax in axes[len(num_cols):]:
    ax.axis('off')

fig.suptitle('Box Plots for Outlier Detection', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.show()

# 4.6 Categorical Features Analysis
cat_cols = train.select_dtypes(include=['object']).columns
cat_cols = [col for col in cat_cols if col != 'Personality']
print(f"\n📝 Categorical features ({len(cat_cols)}): {list(cat_cols)}")

if len(cat_cols) > 0:
    for col in cat_cols:
        print(f"\n{col} unique values: {train[col].nunique()}")
        print(f"{col} value counts:")
        print(train[col].value_counts().head())

# --- 5. DATA PREPROCESSING & FEATURE ENGINEERING ---
print("\n" + "="*50)
print("🔧 STEP 3: DATA PREPROCESSING & FEATURE ENGINEERING")
print("="*50)

# 5.1 Prepare features and target
X = train.drop(['id', 'Personality'], axis=1)
y = train['Personality']

print(f"Features shape: {X.shape}")
print(f"Target shape: {y.shape}")

# 5.2 Handle missing values
print("\n🔍 Handling missing values:")
print("Missing values before imputation:")
print(X.isnull().sum())

# Impute numerical features
num_features = X.select_dtypes(include=[np.number]).columns
if len(num_features) > 0:
    num_imputer = SimpleImputer(strategy='median')
    X[num_features] = num_imputer.fit_transform(X[num_features])

# Impute categorical features
cat_features = X.select_dtypes(include=['object']).columns
if len(cat_features) > 0:
    cat_imputer = SimpleImputer(strategy='most_frequent')
    X[cat_features] = cat_imputer.fit_transform(X[cat_features])

print("Missing values after imputation:")
print(X.isnull().sum().sum())

# 5.3 Encode categorical variables
if len(cat_features) > 0:
    print(f"\n🔤 Encoding categorical features: {list(cat_features)}")
    encoder = ce.OneHotEncoder(cols=cat_features, use_cat_names=True)
    X = encoder.fit_transform(X)
    print(f"Features after encoding: {X.shape}")

# 5.4 Scale numerical features
print("\n📏 Scaling numerical features:")
scaler = StandardScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)
print("✅ Features scaled successfully")

# 5.5 Handle class imbalance with SMOTE
print("\n⚖️ Handling class imbalance:")
print("Before SMOTE:")
print(pd.Series(y).value_counts())

smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X_scaled, y)

print("After SMOTE:")
print(pd.Series(y_resampled).value_counts())

# 5.6 Split data
X_train, X_val, y_train, y_val = train_test_split(
    X_resampled, y_resampled, test_size=0.2, stratify=y_resampled, random_state=42
)

print(f"\n✅ Data split completed:")
print(f"Training set: {X_train.shape}")
print(f"Validation set: {X_val.shape}")

# --- 6. MODEL DEFINITIONS ---
print("\n" + "="*50)
print("🤖 STEP 4: MODEL DEFINITIONS")
print("="*50)

# Define all models
models = {
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
    'Random Forest': RandomForestClassifier(random_state=42),
    'Gradient Boosting': GradientBoostingClassifier(random_state=42),
    'Extra Trees': ExtraTreesClassifier(random_state=42),
    'SVM': SVC(random_state=42, probability=True),
    'KNN': KNeighborsClassifier(),
    'Naive Bayes': GaussianNB(),
    'Decision Tree': DecisionTreeClassifier(random_state=42),
    'MLP': MLPClassifier(random_state=42, max_iter=1000),
    'XGBoost': xgb.XGBClassifier(random_state=42, eval_metric='logloss'),
    'LightGBM': lgb.LGBMClassifier(random_state=42, verbose=-1),
    'CatBoost': cb.CatBoostClassifier(random_state=42, verbose=False)
}

print(f"✅ {len(models)} models defined")

# --- 7. BASELINE MODEL TRAINING ---
print("\n" + "="*50)
print("🎯 STEP 5: BASELINE MODEL TRAINING")
print("="*50)

baseline_results = {}

for name, model in models.items():
    print(f"\nTraining {name}...")
    try:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_val)
        accuracy = accuracy_score(y_val, y_pred)
        f1 = f1_score(y_val, y_pred, average='weighted')
        
        baseline_results[name] = {
            'accuracy': accuracy,
            'f1_score': f1,
            'model': model
        }
        
        print(f"✅ {name} - Accuracy: {accuracy:.4f}, F1: {f1:.4f}")
        
    except Exception as e:
        print(f"❌ {name} failed: {str(e)}")
        baseline_results[name] = {
            'accuracy': 0,
            'f1_score': 0,
            'model': None
        }

# 7.1 Baseline Results Visualization
print("\n📊 Baseline Model Performance:")
baseline_df = pd.DataFrame([
    {'Model': name, 'Accuracy': results['accuracy'], 'F1_Score': results['f1_score']}
    for name, results in baseline_results.items()
])

plt.figure(figsize=(12, 6))
x = np.arange(len(baseline_df))
width = 0.35

plt.bar(x - width/2, baseline_df['Accuracy'], width, label='Accuracy', alpha=0.8)
plt.bar(x + width/2, baseline_df['F1_Score'], width, label='F1 Score', alpha=0.8)

plt.xlabel('Models')
plt.ylabel('Score')
plt.title('Baseline Model Performance Comparison')
plt.xticks(x, baseline_df['Model'], rotation=45, ha='right')
plt.legend()
plt.tight_layout()
plt.show()

# Find best baseline model
best_baseline = baseline_df.loc[baseline_df['Accuracy'].idxmax()]
print(f"\n🏆 Best baseline model: {best_baseline['Model']}")
print(f"   Accuracy: {best_baseline['Accuracy']:.4f}")
print(f"   F1 Score: {best_baseline['F1_Score']:.4f}")

# --- 8. HYPERPARAMETER OPTIMIZATION ---
print("\n" + "="*50)
print("⚙️ STEP 6: HYPERPARAMETER OPTIMIZATION")
print("="*50)

# Define hyperparameter spaces for top models
hyperparameter_spaces = {
    'Random Forest': {
        'n_estimators': [50, 100, 200, 300],
        'max_depth': [None, 10, 20, 30],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4],
        'max_features': ['sqrt', 'log2', None]
    },
    'XGBoost': {
        'n_estimators': [50, 100, 200, 300],
        'max_depth': [3, 5, 7, 9],
        'learning_rate': [0.01, 0.05, 0.1, 0.2],
        'subsample': [0.8, 0.9, 1.0],
        'colsample_bytree': [0.8, 0.9, 1.0]
    },
    'LightGBM': {
        'n_estimators': [50, 100, 200, 300],
        'max_depth': [3, 5, 7, 9],
        'learning_rate': [0.01, 0.05, 0.1, 0.2],
        'num_leaves': [31, 50, 100],
        'subsample': [0.8, 0.9, 1.0]
    }
}

# Optimize top 3 models
top_models = ['Random Forest', 'XGBoost', 'LightGBM']
optimized_results = {}

for model_name in top_models:
    if model_name in baseline_results and baseline_results[model_name]['model'] is not None:
        print(f"\n🔧 Optimizing {model_name}...")
        
        def objective(trial):
            if model_name == 'Random Forest':
                params = {
                    'n_estimators': trial.suggest_categorical('n_estimators', [50, 100, 200, 300]),
                    'max_depth': trial.suggest_categorical('max_depth', [None, 10, 20, 30]),
                    'min_samples_split': trial.suggest_categorical('min_samples_split', [2, 5, 10]),
                    'min_samples_leaf': trial.suggest_categorical('min_samples_leaf', [1, 2, 4]),
                    'max_features': trial.suggest_categorical('max_features', ['sqrt', 'log2', None])
                }
                model = RandomForestClassifier(**params, random_state=42)
            elif model_name == 'XGBoost':
                params = {
                    'n_estimators': trial.suggest_categorical('n_estimators', [50, 100, 200, 300]),
                    'max_depth': trial.suggest_categorical('max_depth', [3, 5, 7, 9]),
                    'learning_rate': trial.suggest_categorical('learning_rate', [0.01, 0.05, 0.1, 0.2]),
                    'subsample': trial.suggest_categorical('subsample', [0.8, 0.9, 1.0]),
                    'colsample_bytree': trial.suggest_categorical('colsample_bytree', [0.8, 0.9, 1.0])
                }
                model = xgb.XGBClassifier(**params, random_state=42, eval_metric='logloss')
            elif model_name == 'LightGBM':
                params = {
                    'n_estimators': trial.suggest_categorical('n_estimators', [50, 100, 200, 300]),
                    'max_depth': trial.suggest_categorical('max_depth', [3, 5, 7, 9]),
                    'learning_rate': trial.suggest_categorical('learning_rate', [0.01, 0.05, 0.1, 0.2]),
                    'num_leaves': trial.suggest_categorical('num_leaves', [31, 50, 100]),
                    'subsample': trial.suggest_categorical('subsample', [0.8, 0.9, 1.0])
                }
                model = lgb.LGBMClassifier(**params, random_state=42, verbose=-1)
            
            scores = cross_val_score(model, X_resampled, y_resampled, cv=3, scoring='accuracy', n_jobs=-1)
            return scores.mean()
        
        # Create and run study
        study = optuna.create_study(direction='maximize')
        study.optimize(objective, n_trials=20, show_progress_bar=True)
        
        # Train with best parameters
        best_params = study.best_params
        print(f"Best parameters: {best_params}")
        print(f"Best CV score: {study.best_value:.4f}")
        
        # Train final model with best parameters
        if model_name == 'Random Forest':
            best_model = RandomForestClassifier(**best_params, random_state=42)
        elif model_name == 'XGBoost':
            best_model = xgb.XGBClassifier(**best_params, random_state=42, eval_metric='logloss')
        elif model_name == 'LightGBM':
            best_model = lgb.LGBMClassifier(**best_params, random_state=42, verbose=-1)
        
        best_model.fit(X_train, y_train)
        y_pred = best_model.predict(X_val)
        accuracy = accuracy_score(y_val, y_pred)
        f1 = f1_score(y_val, y_pred, average='weighted')
        
        optimized_results[model_name] = {
            'accuracy': accuracy,
            'f1_score': f1,
            'model': best_model,
            'best_params': best_params
        }
        
        print(f"✅ {model_name} optimized - Accuracy: {accuracy:.4f}, F1: {f1:.4f}")

# --- 9. MODEL COMPARISON & SELECTION ---
print("\n" + "="*50)
print("🏆 STEP 7: MODEL COMPARISON & SELECTION")
print("="*50)

# Combine baseline and optimized results
all_results = {}
for name, results in baseline_results.items():
    if results['model'] is not None:
        all_results[f"{name} (Baseline)"] = results

for name, results in optimized_results.items():
    all_results[f"{name} (Optimized)"] = results

# Create comparison DataFrame
comparison_df = pd.DataFrame([
    {'Model': name, 'Accuracy': results['accuracy'], 'F1_Score': results['f1_score']}
    for name, results in all_results.items()
])

print("\n📊 Complete Model Performance Comparison:")
print(comparison_df.sort_values('Accuracy', ascending=False))

# Visualization
plt.figure(figsize=(14, 8))
x = np.arange(len(comparison_df))
width = 0.35

plt.bar(x - width/2, comparison_df['Accuracy'], width, label='Accuracy', alpha=0.8, color='skyblue')
plt.bar(x + width/2, comparison_df['F1_Score'], width, label='F1 Score', alpha=0.8, color='lightcoral')

plt.xlabel('Models')
plt.ylabel('Score')
plt.title('Complete Model Performance Comparison')
plt.xticks(x, comparison_df['Model'], rotation=45, ha='right')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# Select best model
best_model_name = comparison_df.loc[comparison_df['Accuracy'].idxmax(), 'Model']
best_model_results = all_results[best_model_name]
best_model = best_model_results['model']

print(f"\n🏆 BEST MODEL: {best_model_name}")
print(f"   Accuracy: {best_model_results['accuracy']:.4f}")
print(f"   F1 Score: {best_model_results['f1_score']:.4f}")

# --- 10. DETAILED EVALUATION OF BEST MODEL ---
print("\n" + "="*50)
print("📋 STEP 8: DETAILED EVALUATION OF BEST MODEL")
print("="*50)

# Detailed evaluation
y_pred_best = best_model.predict(X_val)
y_pred_proba = best_model.predict_proba(X_val)

print(f"\n📊 Detailed Classification Report for {best_model_name}:")
print(classification_report(y_val, y_pred_best))

# Confusion Matrix
plt.figure(figsize=(8, 6))
cm = confusion_matrix(y_val, y_pred_best)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=best_model.classes_, 
            yticklabels=best_model.classes_)
plt.title(f'Confusion Matrix - {best_model_name}')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.tight_layout()
plt.show()

# Feature Importance (if available)
if hasattr(best_model, 'feature_importances_'):
    print(f"\n📈 Feature Importance for {best_model_name}:")
    feature_importance = pd.DataFrame({
        'feature': X_train.columns,
        'importance': best_model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print("Top 10 most important features:")
    print(feature_importance.head(10))
    
    # Plot feature importance
    plt.figure(figsize=(10, 8))
    top_features = feature_importance.head(15)
    plt.barh(range(len(top_features)), top_features['importance'])
    plt.yticks(range(len(top_features)), top_features['feature'])
    plt.xlabel('Feature Importance')
    plt.title(f'Top 15 Feature Importance - {best_model_name}')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.show()

# --- 11. SHAP ANALYSIS ---
print("\n" + "="*50)
print("🔍 STEP 9: SHAP ANALYSIS")
print("="*50)

try:
    # Create SHAP explainer
    if hasattr(best_model, 'feature_importances_'):
        explainer = shap.TreeExplainer(best_model)
        shap_values = explainer.shap_values(X_val.iloc[:100])  # Use subset for speed
        
        # Summary plot
        plt.figure(figsize=(10, 8))
        shap.summary_plot(shap_values, X_val.iloc[:100], plot_type="bar", show=False)
        plt.title(f'SHAP Feature Importance - {best_model_name}')
        plt.tight_layout()
        plt.show()
        
        print("✅ SHAP analysis completed successfully")
    else:
        print("⚠️ SHAP analysis not available for this model type")
        
except Exception as e:
    print(f"⚠️ SHAP analysis failed: {str(e)}")

# --- 12. FINAL MODEL TRAINING ON FULL DATA ---
print("\n" + "="*50)
print("🎯 STEP 10: FINAL MODEL TRAINING")
print("="*50)

# Train final model on full resampled data
print(f"Training final {best_model_name} on full dataset...")
final_model = best_model.__class__(**best_model.get_params())
final_model.fit(X_resampled, y_resampled)

print("✅ Final model trained successfully")

# --- 13. PREDICTIONS ON TEST DATA ---
print("\n" + "="*50)
print("🔮 STEP 11: TEST DATA PREDICTIONS")
print("="*50)

# Prepare test data
X_test = test.drop(['id'], axis=1)

# Apply same preprocessing
if len(num_features) > 0:
    X_test[num_features] = num_imputer.transform(X_test[num_features])

if len(cat_features) > 0:
    X_test[cat_features] = cat_imputer.transform(X_test[cat_features])
    X_test = encoder.transform(X_test)

X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns)

# Make predictions
test_predictions = final_model.predict(X_test)
test_probabilities = final_model.predict_proba(X_test)

print(f"✅ Predictions made for {len(test_predictions)} test samples")

# Create submission file
submission = sample_submission.copy()
submission['Personality'] = test_predictions
submission.to_csv('final_submission.csv', index=False)

print("✅ Submission file saved as 'final_submission.csv'")

# --- 14. MODEL SAVING ---
print("\n" + "="*50)
print("💾 STEP 12: MODEL SAVING")
print("="*50)

# Save the final model
joblib.dump(final_model, 'best_personality_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
if len(cat_features) > 0:
    joblib.dump(encoder, 'encoder.pkl')
joblib.dump(num_imputer, 'num_imputer.pkl')
if len(cat_features) > 0:
    joblib.dump(cat_imputer, 'cat_imputer.pkl')

print("✅ Model and preprocessing components saved:")
print("   - best_personality_model.pkl")
print("   - scaler.pkl")
if len(cat_features) > 0:
    print("   - encoder.pkl")
print("   - num_imputer.pkl")
if len(cat_features) > 0:
    print("   - cat_imputer.pkl")

# --- 15. FINAL SUMMARY ---
print("\n" + "="*50)
print("🎉 FINAL SUMMARY")
print("="*50)

print(f"🏆 Best Model: {best_model_name}")
print(f"📊 Best Accuracy: {best_model_results['accuracy']:.4f}")
print(f"📈 Best F1 Score: {best_model_results['f1_score']:.4f}")
print(f"📁 Total Models Tested: {len(models)}")
print(f"🔧 Models Optimized: {len(optimized_results)}")
print(f"📋 Features Used: {X_train.shape[1]}")
print(f"👥 Training Samples: {X_train.shape[0]}")
print(f"🧪 Validation Samples: {X_val.shape[0]}")
print(f"🔮 Test Predictions: {len(test_predictions)}")

print("\n📁 Generated Files:")
print("   - final_submission.csv")
print("   - best_personality_model.pkl")
print("   - scaler.pkl")
if len(cat_features) > 0:
    print("   - encoder.pkl")
print("   - num_imputer.pkl")
if len(cat_features) > 0:
    print("   - cat_imputer.pkl")

print("\n🚀 Pipeline completed successfully!")
print("Your model is ready for deployment! 🎯") 