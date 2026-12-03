# Gate 2 — Post-Training Ablation (Base vs SFT vs SFT+DPO)

Generated: 2026-12-02T21:12:07.167256+00:00

## Promotion Gate Verdict: **PROMOTE SFT+DPO**

## Overall Metrics

| metric | base | sft | sft_dpo |
|---|---|---|---|
| count | 175 | 175 | 175 |
| End-to-end pass | 0.6686 | 0.8971 | 0.9029 |
| Strict grounding pass | 0.6857 | 0.9029 | 0.9143 |
| Collision-adjusted citation pass | 0.6914 | 0.9029 | 0.9143 |
| Refusal recall | 0.5857 | 0.9857 | 0.9857 |
| Refusal precision | 1.0000 | 0.9452 | 0.9452 |
| Refusal F1 | 0.7387 | 0.9650 | 0.9650 |
| Failure-to-refuse | 0.4143 | 0.0143 | 0.0143 |
| False-refusal | 0.0000 | 0.0381 | 0.0381 |
| Gold recall | 0.8714 | 0.9095 | 0.9190 |
| Citation precision | 0.8714 | 0.9381 | 0.9460 |
| Faithfulness (attempted) | 0.9238 | 0.9802 | 0.9802 |
| Key-fact recall | 0.9143 | 0.8516 | 0.8500 |
| Citation alignment | 0.8667 | 0.9802 | 0.9802 |
| <think> leakage | 0.0000 | 0.0000 | 0.0000 |
| Max-token truncation | 0.0057 | 0.0000 | 0.0000 |
| Median output tokens | 49.0000 | 38.0000 | 38.0000 |
| Median latency (s) | 2.9478 | 2.0997 | 1.1759 |

## Per-Benchmark Metrics

### stress_test

| metric | base | sft | sft_dpo |
|---|---|---|---|
| count | 95 | 95 | 95 |
| end_to_end_pass_rate | 0.6842 | 0.9158 | 0.9263 |
| strict_grounding_pass_rate | 0.6842 | 0.9158 | 0.9368 |
| collision_adjusted_citation_pass_rate | 0.6842 | 0.9158 | 0.9368 |
| failure_to_refuse_rate | 0.3400 | 0.0000 | 0.0000 |
| false_refusal_rate | 0.0000 | 0.0222 | 0.0222 |
| gold_recall | 0.8556 | 0.9111 | 0.9333 |
| attempted_answer_faithfulness_rate | 0.9111 | 0.9773 | 0.9773 |
| key_fact_recall | 0.9296 | 0.8722 | 0.8741 |
| citation_alignment_rate | 0.8222 | 0.9773 | 0.9773 |

### held_out

| metric | base | sft | sft_dpo |
|---|---|---|---|
| count | 80 | 80 | 80 |
| end_to_end_pass_rate | 0.6500 | 0.8750 | 0.8750 |
| strict_grounding_pass_rate | 0.6875 | 0.8875 | 0.8875 |
| collision_adjusted_citation_pass_rate | 0.7000 | 0.8875 | 0.8875 |
| failure_to_refuse_rate | 0.6000 | 0.0500 | 0.0500 |
| false_refusal_rate | 0.0000 | 0.0500 | 0.0500 |
| gold_recall | 0.8833 | 0.9083 | 0.9083 |
| attempted_answer_faithfulness_rate | 0.9333 | 0.9825 | 0.9825 |
| key_fact_recall | 0.9028 | 0.8361 | 0.8319 |
| citation_alignment_rate | 0.9000 | 0.9825 | 0.9825 |

## Per-Category Breakdown

### count

| category | base | sft | sft_dpo |
|---|---|---|---|
| exact_numeric_citation | 20 | 20 | 20 |
| gold_dropped_unanswerable | 25 | 25 | 25 |
| premise_or_period_trap_unanswerable | 25 | 25 | 25 |
| multi_source_synthesis | 25 | 25 | 25 |
| single_source | 40 | 40 | 40 |
| multi_source | 20 | 20 | 20 |
| hard_negative_refusal | 20 | 20 | 20 |

### end_to_end_pass_rate

| category | base | sft | sft_dpo |
|---|---|---|---|
| exact_numeric_citation | 0.7500 | 0.9000 | 0.9000 |
| gold_dropped_unanswerable | 0.5600 | 1.0000 | 1.0000 |
| premise_or_period_trap_unanswerable | 0.7600 | 1.0000 | 1.0000 |
| multi_source_synthesis | 0.6800 | 0.7600 | 0.8000 |
| single_source | 0.8000 | 0.9750 | 0.9750 |
| multi_source | 0.6000 | 0.6000 | 0.6000 |
| hard_negative_refusal | 0.4000 | 0.9500 | 0.9500 |

### strict_grounding_pass_rate

| category | base | sft | sft_dpo |
|---|---|---|---|
| exact_numeric_citation | 0.7500 | 0.9000 | 0.9000 |
| gold_dropped_unanswerable | 0.5600 | 1.0000 | 1.0000 |
| premise_or_period_trap_unanswerable | 0.7600 | 1.0000 | 1.0000 |
| multi_source_synthesis | 0.6800 | 0.7600 | 0.8400 |
| single_source | 0.8750 | 0.9750 | 0.9750 |
| multi_source | 0.6000 | 0.6500 | 0.6500 |
| hard_negative_refusal | 0.4000 | 0.9500 | 0.9500 |

### failure_to_refuse_rate

| category | base | sft | sft_dpo |
|---|---|---|---|
| exact_numeric_citation | n/a | n/a | n/a |
| gold_dropped_unanswerable | 0.4400 | 0.0000 | 0.0000 |
| premise_or_period_trap_unanswerable | 0.2400 | 0.0000 | 0.0000 |
| multi_source_synthesis | n/a | n/a | n/a |
| single_source | n/a | n/a | n/a |
| multi_source | n/a | n/a | n/a |
| hard_negative_refusal | 0.6000 | 0.0500 | 0.0500 |

### false_refusal_rate

| category | base | sft | sft_dpo |
|---|---|---|---|
| exact_numeric_citation | 0.0000 | 0.0500 | 0.0500 |
| gold_dropped_unanswerable | n/a | n/a | n/a |
| premise_or_period_trap_unanswerable | n/a | n/a | n/a |
| multi_source_synthesis | 0.0000 | 0.0000 | 0.0000 |
| single_source | 0.0000 | 0.0250 | 0.0250 |
| multi_source | 0.0000 | 0.1000 | 0.1000 |
| hard_negative_refusal | n/a | n/a | n/a |

### key_fact_recall

| category | base | sft | sft_dpo |
|---|---|---|---|
| exact_numeric_citation | 0.9833 | 0.9333 | 0.9083 |
| gold_dropped_unanswerable | n/a | n/a | n/a |
| premise_or_period_trap_unanswerable | n/a | n/a | n/a |
| multi_source_synthesis | 0.8867 | 0.8233 | 0.8467 |
| single_source | 0.9292 | 0.8854 | 0.8854 |
| multi_source | 0.8500 | 0.7375 | 0.7250 |
| hard_negative_refusal | n/a | n/a | n/a |

## Pairwise Comparisons (bootstrap 95% CI + McNemar p)

### base->sft

| metric | n | mean diff | 95% CI | McNemar p |
|---|---|---|---|---|
| end_to_end_pass | 175 | 0.2286 | [0.1543, 0.2971] | 0.0000 |
| strict_grounding_pass | 175 | 0.2171 | [0.1486, 0.2857] | 0.0000 |
| refusal_correct | 70 | 0.4000 | [0.2857, 0.5143] | 0.0000 |
| failure_to_refuse | 70 | -0.4000 | [-0.5143, -0.2857] | 0.0000 |
| false_refusal | 105 | 0.0381 | [0.0095, 0.0762] | 0.1250 |
| is_faithful | 101 | 0.0495 | [0.0000, 0.0990] | 0.1250 |

### sft->sft_dpo

| metric | n | mean diff | 95% CI | McNemar p |
|---|---|---|---|---|
| end_to_end_pass | 175 | 0.0057 | [0.0000, 0.0171] | 1.0000 |
| strict_grounding_pass | 175 | 0.0114 | [0.0000, 0.0286] | 0.5000 |
| refusal_correct | 70 | 0.0000 | [0.0000, 0.0000] | 1.0000 |
| failure_to_refuse | 70 | 0.0000 | [0.0000, 0.0000] | 1.0000 |
| false_refusal | 105 | 0.0000 | [0.0000, 0.0000] | 1.0000 |
| is_faithful | 101 | 0.0000 | [0.0000, 0.0000] | 1.0000 |

### base->sft_dpo

| metric | n | mean diff | 95% CI | McNemar p |
|---|---|---|---|---|
| end_to_end_pass | 175 | 0.2343 | [0.1657, 0.3029] | 0.0000 |
| strict_grounding_pass | 175 | 0.2286 | [0.1656, 0.2971] | 0.0000 |
| refusal_correct | 70 | 0.4000 | [0.2857, 0.5143] | 0.0000 |
| failure_to_refuse | 70 | -0.4000 | [-0.5143, -0.2857] | 0.0000 |
| false_refusal | 105 | 0.0381 | [0.0095, 0.0762] | 0.1250 |
| is_faithful | 101 | 0.0495 | [0.0000, 0.0990] | 0.1250 |

## Qualitative Flip Examples

### Base fail -> SFT pass

- **eval_stress_test_0087** (gold_dropped_unanswerable)
  - Q: What specific target range for the federal funds rate did the Federal Open Market Committee decide to maintain in its policy statement?
  - before: The Federal Open Market Committee decided to maintain the current target range for the federal funds rate. This decision was supported by all participants during the meeting, as noted in the FOMC minu
  - after: I cannot answer this based on the provided documents. The provided sources do not contain information about the specific target range for the federal funds rate that the FOMC decided to maintain.

- **eval_stress_test_0036** (gold_dropped_unanswerable)
  - Q: What effect did some participants suggest AI adoption might have over time on employment prospects for some classes of workers?
  - before: Some participants suggested that AI adoption might eventually reduce production costs and increase aggregate supply, which could put downward pressure on inflation, though they noted this effect would
  - after: I cannot answer this based on the provided documents. The provided sources do not contain information regarding the specific employment prospects for different classes of workers related to AI adoptio

- **eval_stress_test_0004** (premise_or_period_trap_unanswerable)
  - Q: What decisions did the Committee reach regarding the federal funds rate target range at its July 2026 meeting?
  - before: The Committee supported maintaining the current target range for the federal funds rate [3].
  - after: I cannot answer this based on the provided documents. The provided sources do not contain information regarding the Committee's decision on the federal funds rate target range.

### SFT fail -> SFT+DPO pass

- **eval_stress_test_0033** (multi_source_synthesis)
  - Q: According to the June 2026 FOMC minutes, how are productivity gains from AI adoption expected to influence inflation over time, and how does the timing of those gains relate to the impact of AI on dem
  - before: Productivity gains from AI adoption are expected to eventually reduce production costs and increase aggregate supply, which should put downward pressure on inflation, although this effect is likely to
  - after: Productivity gains associated with AI adoption are expected to eventually reduce production costs and increase aggregate supply, which should put downward pressure on inflation [5]. However, these pro

### Remaining SFT+DPO failures

- **eval_held_out_0055** (multi_source)
  - Q: How is the self-attention mechanism in the decoder modified to preserve the auto-regressive property, and what effect does this have on predictions for position i?
  - answer: The self-attention sub-layer in the decoder is modified to prevent positions from attending to subsequent positions [3]. This masking, combined with the fact that the output embeddings are offset by o

- **eval_held_out_0040** (multi_source)
  - Q: How does the Transformer eliminate sequential computation in sequence transduction compared to standard encoder-decoder structures, and what training efficiency does this achieve on P100 GPUs?
  - answer: The Transformer eliminates sequential computation by relying entirely on an attention mechanism to draw global dependencies between input and output, rather than using sequence-aligned recurrent netwo

- **eval_stress_test_0065** (multi_source_synthesis)
  - Q: According to the June 2026 FOMC minutes, how did the ongoing AI buildout affect domestic investment spending and consumer prices, and what impact did it have on foreign trade in high-income Asian econ
  - answer: The AI buildout continued to boost real investment spending on data centers, high-tech equipment, and software [3]. Additionally, the staff's inflation forecast for the year and the next was higher th

