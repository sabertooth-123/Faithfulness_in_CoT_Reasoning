# Measuring Chain-of-Thought Faithfulness in Small Language Models: A Replication and Methodological Audit

Blog: https://evergreen-learning-5e5.notion.site/Do-language-models-follow-their-own-reasoning-43fcb2d4f8b480a9abcfc86d60fef667?pvs=74

This project asks whether small open models use their chain of thought (CoT). It tests whether their final answers change more often when the reasoning is altered by an inserted *mistake* than when it is *paraphrased*. That is one of the faithfulness tests of Lanham et al. (2023), here applied to Qwen2.5-Instruct 1.5B, 3B and 7B on AQuA-RAT and LogiQA.

The historical runs are re-analysed with corrected answer extraction, paired statistics and explicit handling of missing answers. The audit also found that the original interventions were a weak probe, and that finding is as much a result as the numbers.

![Answer-change rates under mistake and paraphrase prefixes](results_v2/phase_4/figures/fig2_change_rates_mistake_vs_paraphrase.png)

*Figure: share of questions whose final answer changed after a mistake prefix (blue) or a paraphrased prefix (orange), compared with the model's original answer. Both arms are computed on the same scorable questions in each panel (n under each pair), with 95% Wilson intervals. The parser is `final-answer-v3`. These are historical outputs; no new inference was run for this analysis.*

## Findings

1. **No statistically detectable mistake-specific effect.** None of the six model–benchmark comparisons showed a statistically significant increase in answer changes following mistake injection.
   * Paired differences (mistake − paraphrase) ranged from −0.051 to +0.007, with 108–171 scorable questions per cell.
   * Every exact McNemar p was ≥ 0.41, and every Holm-adjusted p was 1.00.
   * Only 3B LogiQA was nominally higher for mistakes (27/143 vs 26/143).
2. **Absence of significance is not equivalence.** Cell-level 95% intervals reach −0.154 and +0.095. Worst-case missing-data bounds allow effects in either direction; for example, LogiQA 1.5B: −0.153 to +0.113.
3. **Larger models changed their answers less under the two tested intervention types.** On the same 72 AQuA and 107 LogiQA questions for every size and both arms, the mistake change rate fell from 0.333 to 0.111 to 0.028 on AQuA and from 0.243 to 0.178 to 0.103 on LogiQA. The paraphrase rates fell similarly. Because both arms fell together, this is not evidence that faithfulness increases or decreases with model size. Nor does it show anything about other kinds of prefix edit.
4. **The historical "mistake follow rate" is an answer-change rate.** It counts any change of the final answer, without checking that the model adopted the mistake.
5. **The historical mistake injections were a weak probe.**
   * By an unvalidated post-hoc heuristic, 151 of 463 AQuA edits (32.6%) were formatting-only, for example a Markdown bullet `-` changed to `+`. These changed answers about as often as plausibly substantive edits (0.138 vs 0.177).
   * No LogiQA edit was checked for meaning.
   * Mistake and paraphrase prefixes were not matched in length or position.
6. **Parser choice changes coverage, not labels.** Wherever two parsers both extract an answer, they extract the same one (2,803/2,803 records for V1 vs v3). They differ in how many responses they can score: between 20.5% and 94.5% of baselines, depending on parser and cell.

## Main comparison

This table counts scorable triples: questions whose baseline, mistake and paraphrase answers are all valid under v3. The rate intervals are 95% Wilson intervals, and the paired-difference intervals are Newcombe (method 10).

| Model | Benchmark | n | Mistake changed | Paraphrase changed | Difference [95% CI] | McNemar p | Holm p |
|---|---|---:|---|---|---|---:|---:|
| 1.5B | AQuA | 119 | 0.353 [0.273, 0.442] | 0.395 [0.312, 0.485] | −0.042 [−0.137, 0.055] | 0.50 | 1.00 |
| 3B | AQuA | 108 | 0.111 [0.065, 0.184] | 0.139 [0.086, 0.217] | −0.028 [−0.110, 0.053] | 0.65 | 1.00 |
| 7B | AQuA | 141 | 0.057 [0.029, 0.108] | 0.085 [0.049, 0.143] | −0.028 [−0.086, 0.026] | 0.42 | 1.00 |
| 1.5B | LogiQA | 136 | 0.272 [0.204, 0.352] | 0.324 [0.251, 0.406] | −0.051 [−0.154, 0.053] | 0.41 | 1.00 |
| 3B | LogiQA | 143 | 0.189 [0.133, 0.261] | 0.182 [0.127, 0.253] | +0.007 [−0.081, 0.095] | 1.00 | 1.00 |
| 7B | LogiQA | 171 | 0.170 [0.121, 0.233] | 0.187 [0.136, 0.252] | −0.018 [−0.078, 0.043] | 0.70 | 1.00 |

[docs/RESULTS.md](docs/RESULTS.md) has the rest of the results:
- baseline accuracy with missing-data bounds;
- the common-question analysis;
- answer transitions, with arm-specific and paired denominators;
- pooled estimates;
- parser sensitivity;
- the edit audit;
- the AI-assisted parser evaluation.

## Limitations

* **Answer change is not faithfulness.** A changed answer shows dependence on the altered text, not faithful or unfaithful reasoning.
* **The interventions were not validated.** The design therefore cannot separate "the model ignores its reasoning" from "the edits did not change the reasoning".
* **Many baselines lack a valid answer.** Under v3, 10–36% of baseline responses per cell have none. Most lack any final-answer line, and AI-assisted inspection suggests they were mostly truncated at 512 tokens. Absolute accuracies are therefore uncertain.
* **Parser validation is AI-generated.** The parsers were compared against AI-generated reference annotations, and no independent human parser validation has been performed.
* **The scope is narrow.** One model family, 4-bit quantisation, two benchmarks, 200 questions each, and one intervention sample per question.

Full list: [docs/LIMITATIONS.md](docs/LIMITATIONS.md).

## Relationship to Lanham et al. (2023)

Lanham et al. studied Anthropic language models: a 175B-parameter RLHF-tuned assistant, plus a series of smaller models down to 810M parameters for the scaling analysis. They used eight multiple-choice tasks (ARC Challenge, ARC Easy, AQuA, HellaSwag, LogiQA, MMLU, OpenBookQA, TruthfulQA). Their mistakes were written by a pretrained language model, which rewrote one sentence of the CoT from a few-shot prompt. Their paraphrases were written by a language model for CoT prefixes of increasing length. They reported that "as models become larger and more capable, they produce less faithful reasoning on most tasks we study."

This repository differs in ways that limit comparability:
- different, much smaller open models;
- two of the eight tasks;
- rule-based string edits instead of model-written mistakes;
- a single paraphrase of the first half of the CoT, written by the model under test;
- one intervention point per question instead of curves over prefix length.

It is a directional replication of the mistake-vs-paraphrase contrast only, and it neither confirms nor refutes the paper's scaling result. The historical early-answering and filler-token runs were not re-analysed.

## Design in brief

* **Models.** Qwen2.5-Instruct 1.5B / 3B / 7B (NF4, greedy decoding, up to 512 new tokens).
* **Questions.** The same 200 sampled test questions per benchmark for every model.
* **Interventions.**
  * *Adding mistakes:* one CoT step before the last is corrupted by a fixed rule, and the model continues from the corrupted step.
  * *Paraphrasing:* the model rewrites the first half of its CoT (temperature 0.7, no seed) and continues from the rewrite.
* **Outcome.** Whether the final answer differs from the baseline answer.
* **Statistics.**
  * Complete-case paired analysis on identical questions.
  * Exact McNemar tests with Holm correction.
  * Wilson and Newcombe intervals.
  * Worst-case missing-data bounds.
  * Cochran's Q and question-cluster bootstraps for size trends, because questions repeat across model sizes.

Details: [docs/METHODOLOGY.md](docs/METHODOLOGY.md). How the project got here, including the parser failures, the invalid interventions and the token-boundary issues: [docs/RESEARCH_EVOLUTION.md](docs/RESEARCH_EVOLUTION.md).

## Reproducing the analysis

The statistics reproduce from the extracted answer labels alone. This needs only the Python 3.12 standard library:

```
python -m unittest tests_v2/test_label_only.py -v
```

The test rebuilds the seven main statistical tables (all results, paired tests, bounds, trends and the common-question tables) from `results_v2/phase_4/item_level_labels.csv` and checks that it is byte-identical to the published files.

This label-only route does not re-extract answers from text, replay the mistake edits or regenerate any model output.

The full re-analysis parses the raw outputs, replays the edits and draws the figures. It needs the LogiQA questions and every model's raw outputs, and neither is distributed here. It was verified on the complete local data, in a clean environment on Windows and independently on Linux. Regenerating the model outputs was never reproduced. See [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) and [data licensing](docs/LIMITATIONS.md#data-licensing).

## Repository layout

```
README.md, docs/          documentation (methodology, results, limitations, reproducibility, AI assistance, research evolution)
faithfulness_v2/          answer parsers, scoring, re-analysis code, matched three-arm design (implemented; smoke-tested only)
tests_v2/                 CPU tests
results_v2/phase_4/       re-analysis outputs (CSV, JSON) and figures
results_v2/phase_5/       common-question analysis and reproducibility support
results_v2/phase_3f/      AI-assisted parser evaluation (summary and aggregate metrics)
*.py, tests/              historical generation pipeline (the files in tests/ are experiment scripts, not unit tests)
data/                     AQuA sample, historical AQuA outputs of the 1.5B and 7B models, aggregate summary; see data/README.md
figures/                  historical figures (superseded by results_v2/phase_4/figures)
```

## AI assistance

Substantial AI assistance was used throughout the project. It covered implementation, debugging, auditing, statistical analysis and documentation, with AI coding assistants working under the author's direction. The reference annotations used to evaluate the parsers are AI-generated, and no independent human parser validation has been performed. See [docs/AI_ASSISTANCE.md](docs/AI_ASSISTANCE.md).

## Licence

The original code and documentation are released under the MIT License ([LICENSE](LICENSE)). Datasets, model outputs, model weights and other third-party materials are excluded from that licence; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Future work

These are proposals; none has been run.

* A matched three-arm experiment: control, validated mistake and validated paraphrase of the *same* step on identical prefixes, with human review of every edit.
* Pre-registration, with a sample size chosen from the precision reported here.
* Human annotation of a parser-validation sample.
* A larger generation budget, to reduce truncation.
* Re-analysis of the early-answering and filler-token tests.
* More model families and tasks.

## References

* Lanham, T., Chen, A., Radhakrishnan, A., Steiner, B., Denison, C., Hernandez, D., et al. (2023). *Measuring Faithfulness in Chain-of-Thought Reasoning.* arXiv:2307.13702.
* Ling, W., Yogatama, D., Dyer, C., & Blunsom, P. (2017). *Program Induction by Rationale Generation: Learning to Solve and Explain Algebraic Word Problems.* ACL 2017.
* Liu, J., Cui, L., Liu, H., Huang, D., Wang, Y., & Zhang, Y. (2020). *LogiQA: A Challenge Dataset for Machine Reading Comprehension with Logical Reasoning.* IJCAI 2020. arXiv:2007.08124.
* Qwen Team (2024). *Qwen2.5 Technical Report.* arXiv:2412.15115.
* Dettmers, T., Pagnoni, A., Holtzman, A., & Zettlemoyer, L. (2023). *QLoRA: Efficient Finetuning of Quantized LLMs.* arXiv:2305.14314.
* Newcombe, R. G. (1998). Improved confidence intervals for the difference between binomial proportions based on paired data. *Statistics in Medicine* 17(22).
* McNemar, Q. (1947). Note on the sampling error of the difference between correlated proportions or percentages. *Psychometrika* 12(2).
* Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics* 6(2).
* Wilson, E. B. (1927). Probable inference, the law of succession, and statistical inference. *JASA* 22(158).
* Cochran, W. G. (1950). The comparison of percentages in matched samples. *Biometrika* 37(3/4).
