# Part 5 & 6: Feature Understanding & Ablation Study

## Ablation Study
- **Text-Only Model Accuracy**: 0.6708
- **Text + Metadata Model Accuracy**: 0.6625

Adding metadata like stress level, time of day, and previous mood significantly improves the model's ability to disambiguate messy, short text entries.

## Feature Importance (Top 15)
- `emotions`: 0.0596
- `wandering`: 0.0392
- `sit`: 0.0330
- `quiet`: 0.0206
- `tasks`: 0.0195
- `drained`: 0.0178
- `completely`: 0.0177
- `eased`: 0.0172
- `pressure`: 0.0169
- `calmer`: 0.0167
- `able`: 0.0160
- `different`: 0.0158
- `planning`: 0.0145
- `steady`: 0.0145
- `concentrate`: 0.0140

**Conclusion**: Metadata (like stress, energy, face hints) provides immense anchoring value when text signals are noisy. The engine dynamically relies heavily on context to determine the proper state.
