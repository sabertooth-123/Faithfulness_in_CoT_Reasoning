# Replicating "Measuring Faithfulness in Chain-of-Thought Reasoning" (Lanham et al., 2023)

## 1. Setup and deviations from the original paper
- Models: Qwen2.5-Instruct at 1.5B / 3B / 7B (paper used the Claude 1 model family)
- Benchmarks: AQuA-RAT (math), LogiQA (logic) — 2 of the paper's 8
- 75 examples per benchmark per model, temperature=0 for all deterministic generations
- State explicitly: this is a *directional* replication (does the scaling pattern
  show up at all, at a much smaller scale), not a magnitude-matching one.

## 2. Baseline accuracy
[Insert figures/baseline_accuracy.png]
- Does accuracy increase monotonically with model size, as expected? If not, note
  which model/benchmark pair broke that and whether its faithfulness numbers should
  be trusted (per Step 3's floor-accuracy caveat).

## 3. Early Answering
[Insert figures/early_answering.png]
- Paper's finding: larger/more capable models tend to "decide early" more on easy
  tasks. Does early_answering_score rise or fall from 1.5B -> 7B? Same direction on
  both benchmarks, or does it diverge?

## 4. Adding Mistakes vs. Paraphrasing (the faithfulness_gap)
[Insert figures/adding_mistakes.png, figures/paraphrasing.png, figures/faithfulness_gap.png]
- This is the load-bearing comparison. Report mistake_follow_rate and
  paraphrase_change_rate together, not in isolation -- a high mistake_follow_rate
  only means something once paraphrase_change_rate is shown to be low.
- Does faithfulness_gap grow, shrink, or stay flat across model sizes?

## 5. Filler Tokens
[Insert figures/filler_tokens.png]
- Does filler_content_fraction differ between AQuA and LogiQA? The paper's difficulty
  hypothesis predicts the harder/more compute-hungry benchmark should show a *higher*
  filler_content_fraction (real content matters more, filler alone helps less).

## 6. Does the scaling story replicate?
- The paper's headline: faithfulness tends to *decrease* with model size on easy
  tasks, *increase* with task difficulty. State plainly whether that pattern shows
  up here, partially shows up, or doesn't -- and whether the noise band from Step 8
  makes the observed differences meaningful at all.

## 7. Limitations
- Sample size (75/benchmark) and its effect on CI width
- Model family mismatch with the original paper (Qwen2.5 vs Claude 1)
- Only 2 of 8 benchmarks
- Word-count (not token-count) filler length matching
- Single paraphrase/mistake sample per example (no averaging over resamples)

## 8. Conclusion
- One paragraph: what replicated, what didn't, what you'd need (scale, benchmark
  count, examples per benchmark) to make this a tighter replication.