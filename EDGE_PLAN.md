# Edge & Offline Thinking

## Overview
This document explains how our Emotion Intelligence Engine can be deployed in offline and edge environments (like a mobile device, smartwatch, or local desktop), handling sensitive emotional data securely without relying on cloud APIs.

## Architecture & Model Choices
For offline and strictly on-device operations, the models must be highly optimized for size and latency:
1. **Core Processing (State & Intensity)**:
   - We use **XGBoost Classifier/Regressor**, which typically compiles to just a few megabytes.
   - Using libraries like `treelite` or `ONNX Runtime` can compress these trees and compile them to C++ for <1ms inference times on mobile CPUs.
2. **Text Featurization**:
   - `TfidfVectorizer` (scikit-learn) with a predefined 1000-vocabulary relies purely on dictionary lookups and word-counts. To run on mobile, we can port this to a tiny native text tokenizer (e.g. C++ or Swift).
3. **Conversational Responses (SLM)**:
   - Currently, we use `google/flan-t5-small` (~300MB). 
   - To make it even more mobile-friendly, we can aggressively quantize the model to 8-bit or 4-bit using `GGUF` format via `llama.cpp` or CoreML. This would shrink the model to ~100-150MB, allowing it to easily fit in the RAM of any modern smartphone.
   - For ultra-low-end devices (e.g. smartwatches), a highly curated Rule/Template Engine acts as the absolute ultimate fallback, requiring NO memory overhead.

## Tradeoffs

| Capability | Size | Latency | Quality/Nuance | Privacy |
|-----------|------|---------|----------------|---------|
| **Core XGBoost Models** | <5MB | ~1ms | Excellent text & metadata fusion | 100% Local |
| **Flan-T5-Small (SLM)** | ~300MB | 1-3 sec (CPU) | High empathy, generative text | 100% Local |
| **Quantized SLM (4-bit)** | ~150MB | 0.5 sec (CPU) | Slight grammar hits possible | 100% Local |
| **Rule-Based Fallback** | 0MB | <1ms | Fixed templates, less conversational | 100% Local |

## Handling Edge Cases robustly
1. **Very short text ("ok", "fine")**: Our engine flags inputs with <3 words as `uncertain_flag = 1`. The text model degrades gracefully but the XGBoost model compensates by heavily weighing metadata (`stress`, `energy`, `time_of_day`).
2. **Missing variables**: Unrecorded values (e.g. `sleep_hours=NaN`) are automatically median-imputed, keeping the pipeline completely operational instead of crashing.
3. **Contradictory Signals**: If a user's text says "I'm extremely ecstatic and joyful" but `energy_level` is 1 and `stress_level` is 5, the model's conflicting signals will naturally flatten its confidence margin. This properly activates the `uncertain_flag = 1` logic, alerting the UX to tread carefully.
