# One GPU Hour for Chinese Statute Citation

**How should we spend one GPU hour on Chinese statute citation, and when does retrieval help?** On 150 STARD questions, adding the same three passages changed the number of correct citations by **+31, +3 and −25** for the 0.8B, 4B and 27B base models. All six adjusted intervals for reallocating ten minutes of supervised training included zero. The panel had been used in earlier experiments.

Run `python3 verify.py` from this directory to print the main table and check the archived outcomes. The repository root contains earlier experiments. If you downloaded the supplement, run the same command from its extracted root.

Reproduction material for [CUHK-Shenzhen NLP, Fall 2026, B11](https://nlp-course-cuhksz.github.io/final-project.html#B11). Start with [the 21-row comparison](STAGE_RESULTS.csv). All rows use seed 7 and the same 150 legal questions, 300 general controls and 36 missing-fact controls. The follow-up and validation folders use other protocols.

## Reproduce the paper

From the root of this directory, use Python 3.11 or later. These commands require no GPU, network, private data or API key.

```bash
python3 verify.py
python3 replay.py
```

The first command checks the manifest and recovers counts, paired gains, budget tolerances and seed comparisons from case-aligned binary outcomes. The second prints the main counts and the separate rank-fusion comparison. The fixed reference output is in expected.txt. To repeat the stratified 10,000-draw confidence intervals, run the following commands in an environment with NumPy.

```bash
python3 -m pip install numpy==2.2.6
python3 recompute_ci.py
```

The primary six contrasts are D minus C and E minus C at each scale. The replay uses two-sided bounds with a Bonferroni family size of six. The historical follow-up uses a percentile interval on within-question seed averages. In round 3 the paired comparisons average the seed difference for each question before stratified resampling. The 54 questions are exploratory validation data.

## Score new model outputs

[DATA_CARD.md](DATA_CARD.md) gives the acquisitions and restrictions. Use a private output directory outside this repository. With authorized local copies of STARD and CMMLU, the following commands rebuild all three panels. Separate input and reference files keep labels out of inference.

```bash
python3 evaluation/rebuild.py /path/to/STARD.zip ../private
python3 evaluation/controls.py /path/to/cmmlu.zip ../private
python3 evaluation/score.py ../private/test_gold.jsonl ../private/predictions.jsonl
```

Each prediction line contains an id matching test_inputs.jsonl and a prediction string. Missing answers count as misses. The scorer checks the full response against the annotated references. It rejects duplicate or foreign IDs. Keep original questions, answers and private weights out of public forks.

## Files and reading order

| Location | Contents |
|---|---|
| STAGE_RESULTS.csv | Main results, cost, inference, forgetting and automated factual risk by path |
| results/main | Original stages, full chains, seeds, split decisions, format sensitivity, transfer and paired intervals |
| results/followup | Retrieval V4/V5, the independently selected quality study and second-round internal audit |
| results/round3 | Replicated supervision, CPT doses, timing, retrieved evidence, ablations, stress and risk |
| results/early | Preliminary lookup and fixed-candidate experiments. Incomplete panels retain their original denominators |
| evaluation | Pinned split fingerprints, offline recovery of inputs and gold, scoring and anonymous control outcomes |
| legal_b11_budget_v3 | Main experiment code, protocol, source descriptions and environment |
| quality_v3 | Training and validation code for the new 4B experiments, separate configuration and environment |
| legal_b11_v2, quality_v1, quality_v2 | Selected predecessor modules showing data preparation, scoring and retrieval |
| EXPERIMENTS.md | Metric definitions, limitations and scope by study |
| TRAINING.md | Source layout, precise recipes, stage commands and prerequisites |

## Reproducibility boundary

The checked commands reproduce the reported results from the archived outcomes. The source files document training in the original workspace. Recreating training requires separately authorized assets, historical split and index snapshots, and matching hardware. Wall-time training can consume a different number of examples on other hardware. We do not distribute model weights or the private workspace. Do not run any network-based judge for offline verification.

The course project used OpenAI Codex for implementation, process monitoring, analysis, verification and writing. Historical synthetic risk judgments used Codex (GPT-6) and DeepSeek Flash (deepseek-flash). The automated review did not involve human adjudication.
