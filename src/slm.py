import logging

# Set up logger
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

try:
    from transformers import pipeline
except Exception as e:
    pipeline = None
    logger.warning(f"Failed to import transformers: {e}")

class SupportiveMessageGenerator:
    def __init__(self):

        """
        Initializes a lightweight local SLM for generating supportive text.
        We use 'google/flan-t5-small' for very low latency and memory usage locally.
        It generates human-like guidance based on a prompt.
        """
        try:
            logger.info("Loading lightweight local model (google/flan-t5-small)...")
            self.generator = pipeline(
                "text2text-generation", 
                model="google/flan-t5-small", 
                device="cpu"
            )
            self.model_loaded = True
        except Exception as e:
            logger.error(f"Failed to load HuggingFace model: {e}. Falling back to rule-based.")
            self.model_loaded = False

    def generate(self, state, intensity, what, when, stress):
        """
        Generate a conversational message. 
        """
        if not self.model_loaded:
            return self._fallback_message(state, what, when, stress)
            
        # Construct a prompt for Flan-T5 constraint
        prompt = (f"Write a short, empathetic single sentence to someone feeling {state} "
                  f"with a stress level of {stress}/5. Recommend doing {what} {when}.")
        
        try:
            output = self.generator(prompt, max_length=50, num_return_sequences=1, temperature=0.7, do_sample=True)
            text = output[0]['generated_text'].strip()
            
            # Simple cleanup to ensure it sounds like a message
            if not text:
                return self._fallback_message(state, what, when, stress)
            return text.capitalize()
        except Exception as e:
            logger.warning(f"Generation failed: {e}. Using fallback.")
            return self._fallback_message(state, what, when, stress)
            
    def _fallback_message(self, state, what, when, stress):
        """Rule-based fallback message ensuring we never fail."""
        templates = [
            f"I can see you're feeling {state} right now. Let's try some {what.replace('_', ' ')} {when.replace('_', ' ')}.",
            f"It's completely okay to feel {state}. Considering your stress level, giving {what.replace('_', ' ')} a try {when.replace('_', ' ')} might help.",
            f"Taking a moment to acknowledge you feel {state} is powerful. I recommend {what.replace('_', ' ')} {when.replace('_', ' ')} to support yourself."
        ]
        import random
        return random.choice(templates)

# Singleton instance for easy import
slm = None

def generate_supportive_message(row):
    global slm
    if slm is None:
        slm = SupportiveMessageGenerator()
    
    state = row.get('predicted_state', 'okay')
    intensity = row.get('predicted_intensity', 3)
    what = row.get('what_to_do', 'pause')
    when = row.get('when_to_do', 'later_today')
    stress = row.get('stress_level', 3)
    
    return slm.generate(state, intensity, what, when, stress)
