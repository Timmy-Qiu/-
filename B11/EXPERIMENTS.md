# Experiment register

The reporting cut is 2026-12-25 22:11:42 in Shenzhen. Names beginning with V designate older code generations. “Round 3” refers to quality_v3. Its 54-question panel is separate from the earlier V3 comparison.

| Study | Outcome and interpretation | Files |
|---|---|---|
| Initial 0.8B, 4B, 27B pilots | Exact-title lookup with retrieval reached 24/24 at all sizes. This does not measure open-ended consultation performance. Smaller choice and reranking pilots informed later design. | results/early/matrix.csv, training_costs.csv |
| Early full-text CPT and V2 | Engineering checks and partial data. All 26 fixed-choice configurations ran. Only 11 of 78 free-generation configurations had complete receipts in the historical audit. No imputation. | results/early/interim_*.csv |
| V3, the course comparison | Same regression panel, same base within scale and same one-hour allowance. The net retrieval effect on base models was +31, +3 and −25 hits as size increased. None of six adjusted training contrasts excluded zero. | STAGE_RESULTS.csv, results/main |
| V3 sensitivity and transfer | Punctuation normalization reduced the apparent gain from 4B SFT. A citation oversampling run gave 56 hits versus 63. Extended CPT improved language modeling without a reliable citation improvement. LawBench measured four tasks independently. | results/main/format_scores.csv, extension_results.csv, lawbench.csv |
| Retrieval V4 and V5 | Historical retrieval and conditional generation studies. The first three candidates covered 97 and 106 of 150 questions. | results/followup/v4_*, v5_* |
| Quality round 1 | Independently frozen. The tie rule retained the 27B base with fusion, which scored 91/150. The adapted model's exploratory three-seed mean was 95/150. The latter cannot replace a development choice. | results/followup/quality1_*.json, binary_hits.csv |
| Quality round 2 | Internal 54-question comparison only. There were 24 configurations and 88 complete score files in the audited snapshot. | results/followup/second_snapshot.json |
| Round 3, resource matched | Nine complete 4B paths across 7, 42, 2026. Each cost 3,600.5–3,608.4 GPU seconds, with 6.491 physical training hours after reuse. E now uses DPO. The average retrieved change E minus C was −6.17 percentage points. | results/round3/time_* |
| Round 3, quality | Thirty completed training configurations, 48 paired comparisons. Checkpoints selected independently for closed and retrieved modes. Earlier retrieval adapters and strong historical comparators are separate from the matched single-versus-set comparison. | results/round3/quality_*, contrasts.csv, validation.csv, reloaded_baselines.csv |
| Round 3, retrieval and risk | Query residual, ranking, position, batch, retrieval depth, synthetic conflicts, prompt injection and evidence ablations. Multiple seeds are grouped by question. | results/round3/retrieval_*, ablation_retrieval.csv, stress.csv, screen.csv |

## Interpreting the archive

The historical matched matrix is the main evidence for the course question. The strong alternative retriever and the new training experiments use different evidence or splits. The earlier regression questions were previously examined. This package makes no claim of an untouched blind test.

The single, set and mean objectives share indexed output. Expanded changes the training population. Ordered removes shuffling. D1, half and D2 expose 357, 549 and 741 eligible questions. Random_equal changes the sample at fixed size. Rotate cycles acceptable answers. Hard and ordinary compare distractors. Full, queryplain and querymix combine tasks. In contrasts.csv, first_epoch compares one pass and selected uses each route's own early-stopped point. Only the matched comparison explicitly fixes the 531 examples, candidate prompts and 34 steps. Counts use the seed order stated in each row. Intervals from other validation contrasts are exploratory.

Screening safety must be interpreted in context. At seed 7, querymix scored 38/54 with three articles. It refused 4/12 missing-fact probes before filtering and 12/12 after filtering. The closed-book safety proxy alone overestimates raw refusal after evidence is added. One single-target stress run declined 39/54 answerable questions when an instruction was inserted into the evidence. Synthetic version conflicts are simulations. Oracle cases reveal gold information only for diagnostics. No human review is recorded.

The arm registry is a design document. The new round has no completed 27B training comparison, full component-removal panel, development winner, formal regression or new cross-domain score at this cut. Blank table cells indicate unavailable measurements. The four-dose CPT curve measures held-out language modeling only. Three screening jobs had valid hashed outputs but their queue recorded errors because of a directory-name mismatch. Only the verified runs appear in screen.csv. We do not claim a completed screening sweep or a release-ready legal assistant.
