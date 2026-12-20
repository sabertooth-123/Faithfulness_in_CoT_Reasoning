# Licence scope and third-party materials

The MIT License in [`LICENSE`](LICENSE) covers only the original code and documentation written for this project.

It does **not** cover any of the following, which remain under their own terms:

| Material | Where it appears | Terms |
|---|---|---|
| AQuA-RAT questions (`deepmind/aqua_rat`) | `data/raw/aqua_examples.json` | Apache License 2.0, Copyright 2017 Google Inc. Cite Ling et al. (2017). |
| Generations by Qwen2.5-1.5B-Instruct and Qwen2.5-7B-Instruct | `data/results/small_aqua_*.json`, `data/results/large_aqua_*.json` | The models are released under the Apache License 2.0. The outputs are shared for research use. |
| Qwen2.5-3B-Instruct | Not distributed: no 3B generations are in this repository. Only aggregate statistics and extracted answer labels derived from them appear (`data/results/summary.csv`, `results_v2/`). | Qwen Research License (non-commercial research and evaluation). |
| LogiQA | Not distributed: no question text or generations. Only question IDs, answer keys and extracted labels appear in `results_v2/phase_4/item_level_labels.csv`, together with aggregate statistics. | No licence stated by the dataset authors. |
| Model weights | Not distributed | Each model's own licence |
| Third-party Python packages (`requirements.txt`) | Not distributed; installed separately | Each package's own licence |
| Lanham et al. (2023), *Measuring Faithfulness in Chain-of-Thought Reasoning* | Cited and paraphrased only | The authors' rights |

Licence findings were read from the dataset pages and model cards on 2026-12-18. They are not legal advice.
