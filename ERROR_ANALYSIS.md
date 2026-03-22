# Error Analysis

## Overview
Out of 240 validation samples, the model made 99 errors. Some errors stem from ambiguous text, contradictory signals, or extremely short text.

## Top 10 Failure Cases Insights

### Case 1
- **True State:** mixed
- **Predicted State:** calm (Confidence: 0.99)
- **Text:** "During the session felt good for a moment. Later it changed felt lighter, not fully though."
- **Context:** Stress: 1, Energy: 2, Time: morning
- **What went wrong / Why:** The text may contain elements typical for calm, whereas the user's actual state label was mixed.
- **How to improve:** Better capturing of nuanced linguistic modifiers or dealing with noisy/conflicting context labels.

### Case 2
- **True State:** mixed
- **Predicted State:** overwhelmed (Confidence: 0.98)
- **Text:** "At first felt heavy."
- **Context:** Stress: 3, Energy: 3, Time: evening
- **What went wrong / Why:** The text may contain elements typical for overwhelmed, whereas the user's actual state label was mixed.
- **How to improve:** Better capturing of nuanced linguistic modifiers or dealing with noisy/conflicting context labels.

### Case 3
- **True State:** neutral
- **Predicted State:** calm (Confidence: 0.98)
- **Text:** "By the end felt lighter, not fully though."
- **Context:** Stress: 4, Energy: 2, Time: morning
- **What went wrong / Why:** The text may contain elements typical for calm, whereas the user's actual state label was neutral.
- **How to improve:** Better capturing of nuanced linguistic modifiers or dealing with noisy/conflicting context labels.

### Case 4
- **True State:** calm
- **Predicted State:** overwhelmed (Confidence: 0.94)
- **Text:** "felt heavy"
- **Context:** Stress: 5, Energy: 2, Time: afternoon
- **What went wrong / Why:** The text may contain elements typical for overwhelmed, whereas the user's actual state label was calm.
- **How to improve:** Better capturing of nuanced linguistic modifiers or dealing with noisy/conflicting context labels.

### Case 5
- **True State:** neutral
- **Predicted State:** focused (Confidence: 0.92)
- **Text:** "mixed honestly"
- **Context:** Stress: 4, Energy: 4, Time: morning
- **What went wrong / Why:** The text may contain elements typical for focused, whereas the user's actual state label was neutral.
- **How to improve:** Better capturing of nuanced linguistic modifiers or dealing with noisy/conflicting context labels.

### Case 6
- **True State:** calm
- **Predicted State:** mixed (Confidence: 0.89)
- **Text:** "mind was all over the place ..."
- **Context:** Stress: 2, Energy: 2, Time: night
- **What went wrong / Why:** The text may contain elements typical for mixed, whereas the user's actual state label was calm.
- **How to improve:** Better capturing of nuanced linguistic modifiers or dealing with noisy/conflicting context labels.

### Case 7
- **True State:** mixed
- **Predicted State:** focused (Confidence: 0.89)
- **Text:** "it was fine"
- **Context:** Stress: 3, Energy: 5, Time: night
- **What went wrong / Why:** The text may contain elements typical for focused, whereas the user's actual state label was mixed.
- **How to improve:** Better capturing of nuanced linguistic modifiers or dealing with noisy/conflicting context labels.

### Case 8
- **True State:** calm
- **Predicted State:** mixed (Confidence: 0.88)
- **Text:** "During the session got distracted again. Then it shifted kept thinking about work."
- **Context:** Stress: 4, Energy: 4, Time: night
- **What went wrong / Why:** The text may contain elements typical for mixed, whereas the user's actual state label was calm.
- **How to improve:** Better capturing of nuanced linguistic modifiers or dealing with noisy/conflicting context labels.

### Case 9
- **True State:** neutral
- **Predicted State:** focused (Confidence: 0.87)
- **Text:** "at first helped me plan my day. later it changed mind was all over the place. ..."
- **Context:** Stress: 3, Energy: 1, Time: evening
- **What went wrong / Why:** The text may contain elements typical for focused, whereas the user's actual state label was neutral.
- **How to improve:** Better capturing of nuanced linguistic modifiers or dealing with noisy/conflicting context labels.

### Case 10
- **True State:** focused
- **Predicted State:** restless (Confidence: 0.83)
- **Text:** "Honestly felt better after a bit."
- **Context:** Stress: 3, Energy: 2, Time: evening
- **What went wrong / Why:** The text may contain elements typical for restless, whereas the user's actual state label was focused.
- **How to improve:** Better capturing of nuanced linguistic modifiers or dealing with noisy/conflicting context labels.

