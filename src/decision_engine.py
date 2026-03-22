import pandas as pd

def get_action_and_time(row):
    """
    Decide What to do and When to do it based on predictions and metadata.
    Inputs: predicted_state, predicted_intensity, stress_level, energy_level, time_of_day
    """
    state = str(row.get('predicted_state', '')).lower()
    intensity = int(row.get('predicted_intensity', 3))
    stress = int(row.get('stress_level', 3))
    energy = int(row.get('energy_level', 3))
    time_of_day = str(row.get('time_of_day', 'Morning')).lower()
    
    # Defaults
    what = 'pause'
    when = 'later_today'
    
    # High Stress Handling (Priority 1)
    if stress >= 4:
        what = 'box_breathing' if intensity >= 4 else 'grounding'
        when = 'now'
    
    # Low Energy / Exhaustion (Priority 2)
    elif energy <= 2:
        if time_of_day in ['evening', 'night']:
            what = 'rest'
            when = 'tonight'
        else:
            what = 'sound_therapy'
            when = 'within_15_min'
            
    # Positive / High Energy State (Priority 3)
    elif energy >= 4 and state in ['happy', 'focused', 'calm', 'motivated', 'joy']:
        what = 'deep_work'
        if time_of_day == 'night':
            when = 'tomorrow_morning'
        else:
            when = 'within_15_min' if intensity >= 4 else 'later_today'
            
    # Negative / Reflective State (Priority 4)
    elif state in ['sad', 'anxious', 'angry', 'frustrated', 'confused']:
        what = 'journaling'
        when = 'within_15_min' if stress >= 3 else 'tonight'
        
    # General / Moderate (Priority 5)
    else:
        if time_of_day == 'morning':
            what = 'light_planning'
            when = 'now'
        elif time_of_day == 'afternoon':
            what = 'movement'
            when = 'later_today'
        else:
            what = 'yoga'
            when = 'tonight'
            
    return what, when

def batch_decision_engine(df):
    """
    Apply rules to dataframe. Returns dataframe with 'what_to_do' and 'when_to_do' columns.
    """
    decisions = df.apply(get_action_and_time, axis=1)
    df['what_to_do'] = [d[0] for d in decisions]
    df['when_to_do'] = [d[1] for d in decisions]
    return df
