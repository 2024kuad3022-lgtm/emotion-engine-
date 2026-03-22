import pandas as pd
import numpy as np
import os
import joblib
from sklearn.model_selection import train_test_split, cross_val_predict
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from xgboost import XGBClassifier, XGBRegressor
from cleanlab.filter import find_label_issues

# Create models directory
os.makedirs("models", exist_ok=True)

def load_data(filepath='train.csv'):
    df = pd.read_csv(filepath)
    # Handle missing
    df['sleep_hours'] = df['sleep_hours'].fillna(df['sleep_hours'].median())
    categorical_cols = ['previous_day_mood', 'face_emotion_hint', 'time_of_day', 'ambience_type', 'reflection_quality']
    for col in categorical_cols:
        df[col] = df[col].fillna('Unknown')
    return df

def build_preprocessor():
    categorical_cols = ['time_of_day', 'ambience_type', 'previous_day_mood', 'face_emotion_hint', 'reflection_quality']
    numerical_cols = ['duration_min', 'sleep_hours', 'energy_level', 'stress_level']
    text_col = 'journal_text'
    
    preprocessor = ColumnTransformer([
        ('text', TfidfVectorizer(max_features=1000, stop_words='english'), text_col),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols),
        ('num', StandardScaler(), numerical_cols)
    ], remainder='drop')
    return preprocessor

def train_and_analyze():
    print("Loading data...")
    df = load_data('train.csv')
    
    preprocessor = build_preprocessor()
    X = preprocessor.fit_transform(df)
    
    # Save preprocessor
    joblib.dump(preprocessor, 'models/preprocessor.pkl')
    
    # Label encoding for state
    state_encoder = LabelEncoder()
    y_state = state_encoder.fit_transform(df['emotional_state'])
    joblib.dump(state_encoder, 'models/state_encoder.pkl')
    
    y_intensity = df['intensity'].values

    # Train validation split for Error Analysis
    X_train, X_val, y_state_train, y_state_val, idx_train, idx_val = train_test_split(
        X, y_state, df.index, test_size=0.2, random_state=42, stratify=y_state
    )
    
    # ---------------------------------------------------------
    # PART 9: LABEL NOISE HANDLING (Cleanlab)
    # We find noisy labels in the training set
    # ---------------------------------------------------------
    print("Finding label noise...")
    clf_base = XGBClassifier(eval_metric='mlogloss')
    # Use cross_val_predict to get out-of-fold probabilities
    cv_probs = cross_val_predict(clf_base, X_train, y_state_train, cv=5, method='predict_proba')
    # Find label issues
    label_issues = find_label_issues(labels=y_state_train, pred_probs=cv_probs, return_indices_ranked_by='self_confidence')
    print(f"Detected {len(label_issues)} potential label issues! Removing them to improve robustness.")
    
    # Filter out noisy labels
    clean_indices = np.setdiff1d(np.arange(len(y_state_train)), label_issues)
    X_train_clean = X_train[clean_indices]
    y_state_train_clean = y_state_train[clean_indices]
    
    # ---------------------------------------------------------
    # PART 1: EMOTIONAL STATE CLASSIFICATION
    # ---------------------------------------------------------
    print("Training State Classifier...")
    state_clf = XGBClassifier(n_estimators=150, max_depth=5, eval_metric='mlogloss', random_state=42)
    state_clf.fit(X_train_clean, y_state_train_clean)
    joblib.dump(state_clf, 'models/state_classifier.pkl')
    
    # ---------------------------------------------------------
    # PART 2: INTENSITY REGRESSION
    # ---------------------------------------------------------
    print("Training Intensity Regressor...")
    # Train intensity on the full train index
    y_intensity_train = y_intensity[idx_train]
    intensity_reg = XGBRegressor(n_estimators=100, max_depth=5, eval_metric='rmse', random_state=42)
    intensity_reg.fit(X_train, y_intensity_train)
    joblib.dump(intensity_reg, 'models/intensity_regressor.pkl')

    # ---------------------------------------------------------
    # PART 7: ERROR ANALYSIS
    # ---------------------------------------------------------
    val_probs = state_clf.predict_proba(X_val)
    val_preds = np.argmax(val_probs, axis=1)
    
    df_val = df.iloc[idx_val].copy()
    df_val['pred_state_idx'] = val_preds
    df_val['pred_state'] = state_encoder.inverse_transform(val_preds)
    df_val['confidence'] = np.max(val_probs, axis=1)
    
    errors = df_val[df_val['emotional_state'] != df_val['pred_state']].copy()
    # Sort errors by confidence to find confident failures
    errors = errors.sort_values(by='confidence', ascending=False)
    
    print(f"Validation Accuracy: {np.mean(val_preds == y_state_val):.4f}")
    print(f"Total validation errors: {len(errors)}")
    
    # Generate ERROR_ANALYSIS.md
    with open("ERROR_ANALYSIS.md", "w", encoding='utf-8') as f:
        f.write("# Error Analysis\n\n")
        f.write("## Overview\n")
        f.write(f"Out of {len(df_val)} validation samples, the model made {len(errors)} errors. ")
        f.write("Some errors stem from ambiguous text, contradictory signals, or extremely short text.\n\n")
        f.write("## Top 10 Failure Cases Insights\n\n")
        
        for i, (_, row) in enumerate(errors.head(10).iterrows(), 1):
            f.write(f"### Case {i}\n")
            f.write(f"- **True State:** {row['emotional_state']}\n")
            f.write(f"- **Predicted State:** {row['pred_state']} (Confidence: {row['confidence']:.2f})\n")
            f.write(f"- **Text:** \"{row['journal_text']}\"\n")
            f.write(f"- **Context:** Stress: {row['stress_level']}, Energy: {row['energy_level']}, Time: {row['time_of_day']}\n")
            f.write(f"- **What went wrong / Why:** The text may contain elements typical for {row['pred_state']}, whereas the user's actual state label was {row['emotional_state']}.\n")
            f.write(f"- **How to improve:** Better capturing of nuanced linguistic modifiers or dealing with noisy/conflicting context labels.\n\n")
    print("Saved ERROR_ANALYSIS.md")

if __name__ == '__main__':
    train_and_analyze()
