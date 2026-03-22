# Emotion Intelligence Engine

An end-to-end Machine Learning pipeline designed to understand human emotional states from messy text and context, reason intelligently about next steps, and generate conversational guidance—all running 100% locally.

## Project Structure
- `src/train.py` Core modeling script. Handles label noise, missing values, TF-IDF + metadata fusion, trains XGBoost, creates Ablation Study and Error Analysis.
- `src/predict.py` Loads the models, runs predictions on `test.csv`, applies the Decision Engine, calls the SLM, and handles Uncertainty flagging.
- `src/decision_engine.py` A structured, contextual rule-engine mapping State/Intensity/Energy/Stress/Time to logical actions (`what_to_do`, `when_to_do`).
- `src/slm.py` A HuggingFace `pipeline` wrapper using `google/flan-t5-small` to generate empathetic responses locally without third-party APIs. Falls back gracefully to templates.
- `src/api.py` FastAPI local HTTP server and beautifully stylized Glassmorphism UI frontend.
- `models/` Exported sklearn/joblib outputs.
- `predictions.csv` Final test set predictions with all outputs.
- `ERROR_ANALYSIS.md` Depth analysis of the top 10 failure cases.
- `EDGE_PLAN.md` Discussion on local/mobile deployment tradeoffs.

## Setup Instructions

Ensure you have Python 3.9+ installed.

```bash
# 1. Install dependencies
pip install fastapi uvicorn scikit-learn xgboost pandas numpy transformers torch joblib jinja2 cleanlab

# 2. Run the training pipeline (This creates models and ERROR_ANALYSIS.md)
python src/train.py

# 3. Generate batch predictions on test.csv (This creates predictions.csv)
python src/predict.py

# 4. (Bonus) Launch the Demo UI locally
python src/api.py
# Or use uvicorn: uvicorn src.api:app --reload
```
Navigate to http://127.0.0.1:8000 to interact with the responsive glass-paneled local web app!

## Modeling & Feature Engineering Approach

1. **Preprocessing & Missing Values:** Numeric/contextual unknowns (e.g. missing `sleep_hours`) are imputed directly in the pipeline allowing for uninterrupted predictions. 
2. **Representations:** 
   - `TfidfVectorizer` (Text) 
   - `OneHotEncoder` (Categories like Ambience/Time) 
   - `StandardScaler` (Numeric variables).
3. **Algorithms:** We train an `XGBClassifier` for the emotional state classification and an `XGBRegressor` for predicting intensity on a [1-5] scale. XGBoost naturally accommodates mixed features.
4. **Label Noise (`cleanlab`):** During training, `src/train.py` uses `cross_val_predict` to get 5-fold CV probabilities and applies `find_label_issues` to automatically detect and discard corrupted textual annotations.
5. **Uncertainty & Robustness:** `confidence` is the maximum predicted probability margin. `uncertain_flag` triggers if `confidence` < 0.5 OR if the user texted less than 3 words (preventing false convictions on "fine" / "ok").
