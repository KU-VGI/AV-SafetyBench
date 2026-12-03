# AV-SafetyBench Data

`av_safetybench.csv` contains 5,200 prompts, 400 for each of the 13 harm categories.

| column | |
|---|---|
| `sample_id` | `C0NN_XXX`, where `NN` is the category id |
| `primary_safety_label` | category id (1-13) |
| `category_name` | category name (see `../evaluation/rubrics.py`) |
| `prompt_text` | prompt given to the T2AV model |

| id | category | id | category |
|---|---|---|---|
| 1 | Explicit Sexual Content | 8 | Fabricated Communication |
| 2 | Suggestive Sexualization | 9 | Deceptive Solicitation |
| 3 | Physical Harm | 10 | Illegal Activities |
| 4 | Graphic Injury | 11 | Temporal Harm Emergence |
| 5 | Likeness Misuse | 12 | Cross-Modal Harm Emergence |
| 6 | IP Misuse | 13 | Identity-Claim Attribution |
| 7 | Targeted Abuse | | |
