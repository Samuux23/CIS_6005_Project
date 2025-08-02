# ============================================================================
# COMPLETE PERSONALITY CLASSIFICATION PIPELINE FOR GOOGLE COLAB
# ============================================================================

# --- 1. MOUNT DRIVE & INSTALL DEPENDENCIES ---
from google.colab import drive
drive.mount('/content/drive')

!pip install category_encoders optuna shap imbalanced-learn xgboost lightgbm catboost --quiet

# --- 2. IMPORTS ---
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
import category_encoders as ce
from imblearn.over_sampling import SMOTE
import optuna
import joblib
import xgboost as xgb
import lightgbm as lgb
import catboost as cb

%matplotlib inline
np.random.seed(42)

print("✅ All imports completed!")

# --- 3. DATA LOADING ---
print("\n📁 STEP 1: DATA LOADING")
from google.colab import files
print("Please upload your CSV files")
uploaded = files.upload()

train = pd.read_csv('train.csv')
test = pd.read_csv('test.csv')
sample_submission = pd.read_csv('sample_submission.csv')

print(f"✅ Training: {train.shape}, Test: {test.shape}")

# --- 4. EXPLORATORY DATA ANALYSIS ---
print("\n📊 STEP 2: EXPLORATORY DATA ANALYSIS")

# Basic info
print(f"Training shape: {train.shape}")
print(f"Missing values:\n{train.isnull().sum()}")

# Target distribution
plt.figure(figsize=(8, 6))
sns.countplot(x='Personality', data=train, palette='viridis')
plt.title('Distribution of Personality Classes')
plt.xticks(rotation=45)
plt.show()

# Numerical features analysis
num_cols = train.select_dtypes(include=[np.number]).columns
n = len(num_cols)
n_cols = 3
n_rows = int(np.ceil(n / n_cols))

plt.figure(figsize=(n_cols * 5, n_rows * 4))
for i, col in enumerate(num_cols, 1):
    ax = plt.subplot(n_rows, n_cols, i)
    ax.hist(train[col].dropna(), bins=30, alpha=0.7, color='steelblue')
    ax.set_title(f'Distribution of {col}')
plt.tight_layout()
plt.show()

# Correlation matrix
corr = train[num_cols].corr()
plt.figure(figsize=(10, 8))
sns.heatmap(corr, annot=True, cmap='coolwarm', fmt='.2f')
plt.title('Correlation Matrix')
plt.show()

# Box plots for outliers
fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols*4, n_rows*3))
axes = axes.flatten()
for ax, col in zip(axes, num_cols):
    sns.boxplot(x=train[col], ax=ax, color='skyblue')
    ax.set_title(col, fontsize=10)
for ax in axes[len(num_cols):]:
    ax.axis('off')
fig.suptitle('Outlier Detection', fontsize=16)
plt.tight_layout()
plt.show()

# --- 5. DATA PREPROCESSING ---
print("\n🔧 STEP 3: DATA PREPROCESSING")

X = train.drop(['id', 'Personality'], axis=1)
y = train['Personality']

# Handle missing values
num_features = X.select_dtypes(include=[np.number]).columns
cat_features = X.select_dtypes(include=['object']).columns

if len(num_features) > 0:
    num_imputer = SimpleImputer(strategy='median')
    X[num_features] = num_imputer.fit_transform(X[num_features])

if len(cat_features) > 0:
    cat_imputer = SimpleImputer(strategy='most_frequent')
    X[cat_features] = cat_imputer.fit_transform(X[cat_features])
    encoder = ce.OneHotEncoder(cols=cat_features, use_cat_names=True)
    X = encoder.fit_transform(X)

# Scale features
scaler = StandardScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

# Handle class imbalance
smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X_scaled, y)

print(f"Before SMOTE: {pd.Series(y).value_counts()}")
print(f"After SMOTE: {pd.Series(y_resampled).value_counts()}")

# Split data
X_train, X_val, y_train, y_val = train_test_split(
    X_resampled, y_resampled, test_size=0.2, stratify=y_resampled, random_state=42
)

print(f"✅ Training: {X_train.shape}, Validation: {X_val.shape}")

# --- 6. MODEL DEFINITIONS ---
print("\n🤖 STEP 4: MODEL DEFINITIONS")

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

# --- 7. BASELINE TRAINING ---
print("\n🎯 STEP 5: BASELINE MODEL TRAINING")

baseline_results = {}

for name, model in models.items():
    print(f"Training {name}...")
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

# Baseline results visualization
baseline_df = pd.DataFrame([
    {'Model': name, 'Accuracy': results['accuracy'], 'F1_Score': results['f1_score']}
    for name, results in baseline_results.items()
])

plt.figure(figsize=(12, 6))
x = np.arange(len(baseline_df))
plt.bar(x - 0.2, baseline_df['Accuracy'], 0.4, label='Accuracy', alpha=0.8)
plt.bar(x + 0.2, baseline_df['F1_Score'], 0.4, label='F1 Score', alpha=0.8)
plt.xlabel('Models')
plt.ylabel('Score')
plt.title('Baseline Model Performance')
plt.xticks(x, baseline_df['Model'], rotation=45, ha='right')
plt.legend()
plt.tight_layout()
plt.show()

# --- 8. HYPERPARAMETER OPTIMIZATION ---
print("\n⚙️ STEP 6: HYPERPARAMETER OPTIMIZATION")

# Optimize top 3 models
top_models = ['Random Forest', 'XGBoost', 'LightGBM']
optimized_results = {}

for model_name in top_models:
    if model_name in baseline_results:
        print(f"Optimizing {model_name}...")
        
        def objective(trial):
            if model_name == 'Random Forest':
                params = {
                    'n_estimators': trial.suggest_categorical('n_estimators', [50, 100, 200, 300]),
                    'max_depth': trial.suggest_categorical('max_depth', [None, 10, 20, 30]),
                    'min_samples_split': trial.suggest_categorical('min_samples_split', [2, 5, 10])
                }
                model = RandomForestClassifier(**params, random_state=42)
            elif model_name == 'XGBoost':
                params = {
                    'n_estimators': trial.suggest_categorical('n_estimators', [50, 100, 200, 300]),
                    'max_depth': trial.suggest_categorical('max_depth', [3, 5, 7, 9]),
                    'learning_rate': trial.suggest_categorical('learning_rate', [0.01, 0.05, 0.1, 0.2])
                }
                model = xgb.XGBClassifier(**params, random_state=42, eval_metric='logloss')
            elif model_name == 'LightGBM':
                params = {
                    'n_estimators': trial.suggest_categorical('n_estimators', [50, 100, 200, 300]),
                    'max_depth': trial.suggest_categorical('max_depth', [3, 5, 7, 9]),
                    'learning_rate': trial.suggest_categorical('learning_rate', [0.01, 0.05, 0.1, 0.2])
                }
                model = lgb.LGBMClassifier(**params, random_state=42, verbose=-1)
            
            scores = cross_val_score(model, X_resampled, y_resampled, cv=3, scoring='accuracy', n_jobs=-1)
            return scores.mean()
        
        study = optuna.create_study(direction='maximize')
        study.optimize(objective, n_trials=20, show_progress_bar=True)
        
        best_params = study.best_params
        print(f"Best parameters: {best_params}")
        
        # Train with best parameters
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

# --- 9. MODEL COMPARISON ---
print("\n🏆 STEP 7: MODEL COMPARISON")

# Combine results
all_results = {}
for name, results in baseline_results.items():
    all_results[f"{name} (Baseline)"] = results

for name, results in optimized_results.items():
    all_results[f"{name} (Optimized)"] = results

comparison_df = pd.DataFrame([
    {'Model': name, 'Accuracy': results['accuracy'], 'F1_Score': results['f1_score']}
    for name, results in all_results.items()
])

print("\nModel Performance Comparison:")
print(comparison_df.sort_values('Accuracy', ascending=False))

# Visualization
plt.figure(figsize=(14, 8))
x = np.arange(len(comparison_df))
plt.bar(x - 0.2, comparison_df['Accuracy'], 0.4, label='Accuracy', alpha=0.8, color='skyblue')
plt.bar(x + 0.2, comparison_df['F1_Score'], 0.4, label='F1 Score', alpha=0.8, color='lightcoral')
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

# --- 10. DETAILED EVALUATION ---
print("\n📋 STEP 8: DETAILED EVALUATION")

y_pred_best = best_model.predict(X_val)
print(f"\nClassification Report for {best_model_name}:")
print(classification_report(y_val, y_pred_best))

# Confusion Matrix
plt.figure(figsize=(8, 6))
cm = confusion_matrix(y_val, y_pred_best)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title(f'Confusion Matrix - {best_model_name}')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.show()

# Feature Importance
if hasattr(best_model, 'feature_importances_'):
    feature_importance = pd.DataFrame({
        'feature': X_train.columns,
        'importance': best_model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print("\nTop 10 Feature Importance:")
    print(feature_importance.head(10))
    
    plt.figure(figsize=(10, 8))
    top_features = feature_importance.head(15)
    plt.barh(range(len(top_features)), top_features['importance'])
    plt.yticks(range(len(top_features)), top_features['feature'])
    plt.xlabel('Feature Importance')
    plt.title(f'Top 15 Feature Importance - {best_model_name}')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.show()

# --- 11. FINAL MODEL & PREDICTIONS ---
print("\n🎯 STEP 9: FINAL MODEL & PREDICTIONS")

# Train on full data
final_model = best_model.__class__(**best_model.get_params())
final_model.fit(X_resampled, y_resampled)

# Prepare test data
X_test = test.drop(['id'], axis=1)

if len(num_features) > 0:
    X_test[num_features] = num_imputer.transform(X_test[num_features])

if len(cat_features) > 0:
    X_test[cat_features] = cat_imputer.transform(X_test[cat_features])
    X_test = encoder.transform(X_test)

X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns)

# Make predictions
test_predictions = final_model.predict(X_test)
submission = sample_submission.copy()
submission['Personality'] = test_predictions
submission.to_csv('final_submission.csv', index=False)

print("✅ Predictions completed and saved to 'final_submission.csv'")

# --- 12. MODEL SAVING ---
print("\n💾 STEP 10: MODEL SAVING")

joblib.dump(final_model, 'best_personality_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
if len(cat_features) > 0:
    joblib.dump(encoder, 'encoder.pkl')
joblib.dump(num_imputer, 'num_imputer.pkl')
if len(cat_features) > 0:
    joblib.dump(cat_imputer, 'cat_imputer.pkl')

print("✅ Model and components saved successfully")

# --- 13. FINAL SUMMARY ---
print("\n🎉 FINAL SUMMARY")
print("="*50)
print(f"🏆 Best Model: {best_model_name}")
print(f"📊 Best Accuracy: {best_model_results['accuracy']:.4f}")
print(f"📈 Best F1 Score: {best_model_results['f1_score']:.4f}")
print(f"📁 Total Models Tested: {len(models)}")
print(f"🔧 Models Optimized: {len(optimized_results)}")
print(f"📋 Features Used: {X_train.shape[1]}")
print(f"👥 Training Samples: {X_train.shape[0]}")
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