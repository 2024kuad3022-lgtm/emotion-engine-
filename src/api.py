from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse
import pandas as pd
import numpy as np
import joblib
from decision_engine import batch_decision_engine
from slm import generate_supportive_message

app = FastAPI(title="Emotion Intelligence Engine", description="Local API for emotional state prediction and guidance")

# Load models
print("Loading models for API...")
try:
    preprocessor = joblib.load('models/preprocessor.pkl')
    state_encoder = joblib.load('models/state_encoder.pkl')
    state_clf = joblib.load('models/state_classifier.pkl')
    intensity_reg = joblib.load('models/intensity_regressor.pkl')
except:
    print("Warning: Models not found. Please run train.py first.")

@app.get("/", response_class=HTMLResponse)
async def home():
    html_content = """
    <!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Emotion Intelligence Engine</title>
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600&display=swap');
        
        body { 
            font-family: 'Inter', sans-serif; 
            background-color: #f4f6f8; 
            color: #333333;
            margin: 0; padding: 0;
            display: flex; justify-content: center; align-items: center; min-height: 100vh;
        }
        
        .glass-panel {
            background: #ffffff;
            border: 1px solid #e1e4e8;
            border-radius: 0;
            padding: 40px;
            width: 90%; max-width: 600px;
            box-shadow: 0 4px 12px rgba(0,0,0,0.05);
        }
        
        h1 { 
            font-weight: 600; 
            margin-bottom: 20px; 
            font-size: 1.8rem; 
            color: #2c3e50; 
        }
        
        label { 
            display: block; 
            margin-top: 15px; 
            font-weight: 600; 
            font-size: 0.9rem; 
            color: #555555;
        }
        
        textarea, input, select {
            width: 100%; padding: 12px; margin-top: 5px;
            border-radius: 0; 
            border: 1px solid #cccccc;
            background: #ffffff; color: #333333;
            font-family: 'Inter', sans-serif;
            box-sizing: border-box;
            transition: border-color 0.2s;
        }
        
        textarea { resize: vertical; height: 100px; }
        
        input:focus, textarea:focus, select:focus { 
            outline: none; 
            border-color: #0056b3; 
        }
        
        button {
            margin-top: 30px; width: 100%; padding: 15px; border: none;
            border-radius: 0; 
            background-color: #0056b3;
            color: white; font-size: 1.1rem; font-weight: 600; cursor: pointer; transition: background-color 0.2s;
        }
        
        button:hover { 
            background-color: #004494; 
        }
        
        #result {
            margin-top: 30px; display: none; padding: 20px;
            border-radius: 0; 
            background: #f8f9fa; border: 1px solid #dee2e6;
        }
        
        .message { 
            font-style: italic; color: #495057; font-size: 1.1rem; margin-top: 10px; border-left: 3px solid #0056b3; padding-left: 10px;
        }
    </style>
</head>
<body>
    <div class="glass-panel">
        <h1>How are you feeling?</h1>
        <form id="emotionForm">
            <label>Reflection / Journal</label>
            <textarea id="journal_text" placeholder="Write about your current state... (e.g. 'I feel a bit overwhelmed and tired.')" required></textarea>
            
            <label>Stress Level (1-5)</label>
            <input type="number" id="stress_level" min="1" max="5" value="3" required>
            
            <label>Energy Level (1-5)</label>
            <input type="number" id="energy_level" min="1" max="5" value="3" required>
            
            <label>Time of Day</label>
            <select id="time_of_day">
                <option value="Morning">Morning</option>
                <option value="Afternoon">Afternoon</option>
                <option value="Evening">Evening</option>
                <option value="Night">Night</option>
            </select>
            
            <button type="submit">Analyze & Get Guidance</button>
        </form>

        <div id="result">
            <h3>Insights</h3>
            <p><strong>Predicted State:</strong> <span id="r_state"></span> (Intensity: <span id="r_intensity"></span>/5)</p>
            <p><strong>Confidence:</strong> <span id="r_conf"></span> <span id="r_flag" style="color: coral; font-size: 0.8rem;"></span></p>
            <hr style="border:0; border-top:1px solid #dee2e6; margin: 15px 0;">
            <p><strong>Recommendation:</strong> <span id="r_what" style="font-weight:600;"></span> <span id="r_when"></span></p>
            <div class="message" id="r_msg"></div>
        </div>
    </div>

    <script>
        document.getElementById('emotionForm').addEventListener('submit', async (e) => {
            e.preventDefault();
            const btn = e.target.querySelector('button');
            btn.innerText = 'Analyzing...';
            
            const payload = {
                journal_text: document.getElementById('journal_text').value,
                stress_level: document.getElementById('stress_level').value,
                energy_level: document.getElementById('energy_level').value,
                time_of_day: document.getElementById('time_of_day').value
            };

            try {
                const res = await fetch('/api/predict', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify(payload)
                });
                const data = await res.json();
                
                document.getElementById('result').style.display = 'block';
                document.getElementById('r_state').innerText = data.predicted_state;
                document.getElementById('r_intensity').innerText = data.predicted_intensity;
                document.getElementById('r_conf').innerText = (data.confidence * 100).toFixed(1) + '%';
                document.getElementById('r_flag').innerText = data.uncertain_flag ? '(Uncertain)' : '';
                document.getElementById('r_what').innerText = data.what_to_do.replace('_', ' ').toUpperCase();
                document.getElementById('r_when').innerText = '@ ' + data.when_to_do.replace('_', ' ').toUpperCase();
                document.getElementById('r_msg').innerText = '"' + data.supportive_message + '"';
            } catch(e) {
                alert('Error running prediction.');
            }
            btn.innerText = 'Analyze & Get Guidance';
        });
    </script>
</body>
</html>
    """
    return html_content

from pydantic import BaseModel
class EmotionInput(BaseModel):
    journal_text: str
    stress_level: int
    energy_level: int
    time_of_day: str

@app.post("/api/predict")
async def api_predict(data: EmotionInput):
    # Create single row df
    row = {
        'journal_text': data.journal_text,
        'stress_level': data.stress_level,
        'energy_level': data.energy_level,
        'time_of_day': data.time_of_day,
        # Default missing reqs
        'sleep_hours': 7.0,
        'ambience_type': 'Unknown',
        'previous_day_mood': 'Unknown',
        'face_emotion_hint': 'Unknown',
        'reflection_quality': 'Unknown',
        'duration_min': 10
    }
    df = pd.DataFrame([row])
    
    # Predict
    X = preprocessor.transform(df)
    probs = state_clf.predict_proba(X)
    pred_idx = np.argmax(probs, axis=1)[0]
    confidence = np.max(probs, axis=1)[0]
    state = state_encoder.inverse_transform([pred_idx])[0]
    
    intensity = intensity_reg.predict(X)[0]
    intensity = int(np.clip(np.round(intensity), 1, 5))
    
    short_text = len(data.journal_text.split()) < 3
    uncertain_flag = int(confidence < 0.5 or short_text)
    
    # Decisions
    df['predicted_state'] = state
    df['predicted_intensity'] = intensity
    df_res = batch_decision_engine(df)
    
    what = df_res['what_to_do'].iloc[0]
    when = df_res['when_to_do'].iloc[0]
    
    # Message
    msg = generate_supportive_message(df_res.iloc[0])
    
    return {
        "predicted_state": state,
        "predicted_intensity": intensity,
        "confidence": float(confidence),
        "uncertain_flag": uncertain_flag,
        "what_to_do": what,
        "when_to_do": when,
        "supportive_message": msg
    }

if __name__ == "__main__":
    import uvicorn
    # Make sure to run from parent directory so `models/` is accessible
    uvicorn.run(app, host="0.0.0.0", port=8000)
