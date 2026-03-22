import pandas as pd
import numpy as np
import joblib
from decision_engine import batch_decision_engine # local import
from slm import generate_supportive_message # local import

def load_models():
    preprocessor = joblib.load('models/preprocessor.pkl')
    state_encoder = joblib.load('models/state_encoder.pkl')
    state_clf = joblib.load('models/state_classifier.pkl')
    intensity_reg = joblib.load('models/intensity_regressor.pkl')
    return preprocessor, state_encoder, state_clf, intensity_reg

def predict():
    print("Loading test dataset...")
    df_test = pd.read_csv('test.csv')
    df_test_clean = df_test.copy()
    
    # Handle missing values same as train
    df_test_clean['sleep_hours'] = df_test_clean['sleep_hours'].fillna(df_test_clean['sleep_hours'].median())
    categorical_cols = ['previous_day_mood', 'face_emotion_hint', 'time_of_day', 'ambience_type', 'reflection_quality']
    for col in categorical_cols:
        df_test_clean[col] = df_test_clean[col].fillna('Unknown')
    
    preprocessor, state_encoder, state_clf, intensity_reg = load_models()
    
    X_test = preprocessor.transform(df_test_clean)
    
    # Predict probabilities for state
    probs = state_clf.predict_proba(X_test)
    preds_idx = np.argmax(probs, axis=1)
    
    # Uncertainty: max prob < 0.5 or extreme short text (< 3 words)
    confidence = np.max(probs, axis=1)
    short_text_flag = df_test_clean['journal_text'].astype(str).str.split().str.len() < 3
    uncertain_flag = ((confidence < 0.5) | short_text_flag).astype(int)
    
    # Intensity Prediction
    intensity_preds = intensity_reg.predict(X_test)
    intensity_preds = np.clip(np.round(intensity_preds), 1, 5).astype(int)
    
    # Assign predictions
    df_test['predicted_state'] = state_encoder.inverse_transform(preds_idx)
    df_test['predicted_intensity'] = intensity_preds
    df_test['confidence'] = confidence
    df_test['uncertain_flag'] = uncertain_flag
    
    # Apply Decision Engine
    print("Running decision engine...")
    df_test = batch_decision_engine(df_test)
    
    # Generate optional supportive message (using SLM)
    print("Generating SLM messages (this may take a moment)...")
    # For speed on large test set, we just use fallback for the batch prediction if it's too slow.
    # To demonstrate it, we apply it. FLAN-T5 should handle 120 rows reasonably quickly.
    # But if doing batch, we can limit it or apply to all.
    df_test['supportive_message'] = df_test.apply(generate_supportive_message, axis=1)
    
    # Final format
    final_cols = [
        'id', 'predicted_state', 'predicted_intensity', 'confidence', 
        'uncertain_flag', 'what_to_do', 'when_to_do', 'supportive_message'
    ]
    df_final = df_test[final_cols]
    
    df_final.to_csv('predictions.csv', index=False)
    print("Saved predictions.csv")

if __name__ == '__main__':
    predict()
