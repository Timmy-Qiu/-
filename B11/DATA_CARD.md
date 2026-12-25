# Data card for statute citation and controls

## Intended use

Chinese statutory citation research. An output should give a single accepted law and article or decline when case evidence is absent. An exact citation does not prove applicability, legal validity on the relevant date, or the quality of advice. Do not use these scores to certify an advisory service.

## Acquire and rebuild

1. Obtain [STARD](https://github.com/oneal2000/STARD/tree/1b9b61fbc21e634f57d1215b03dc2ca46c3cae76) from the authors. Download the [pinned ZIP](https://github.com/oneal2000/STARD/archive/1b9b61fbc21e634f57d1215b03dc2ca46c3cae76.zip) under its source conditions. The archive must contain data/queries.json and data/corpus.jsonl. The repository includes its MIT notice in evaluation/STARD_LICENSE. Dataset documentation and privacy restrictions remain relevant.
2. Obtain cmmlu.zip from [CMMLU](https://huggingface.co/datasets/haonan-li/cmmlu/tree/efcc940752ea4a1ea94d2727f11f83858d64fc8e) at revision efcc940752ea4a1ea94d2727f11f83858d64fc8e. Respect the authors' CC BY-NC-SA 4.0 conditions and any underlying source restrictions. The archive needs test/*.csv. No external dataset is needed to generate the synthetic controls.
3. Run the two reconstruction commands in README.md. They check hashes and emit JSONL pairs of files with matching anonymous IDs. Files ending in _inputs.jsonl contain id and question. Files ending in _gold.jsonl contain id and gold. The STARD gold is a list of accepted reference names. The other two tasks have a single gold string. Keep the generated files private.

## Scope and splits

| Panel | Size | Construction and scoring |
|---|---:|---|
| STARD regression | 150 | Historical development and known previously used examples were isolated before sampling from the eligible pool of 756. Sampled by accepted set size. A separate 64-question development set selected the closed parent. Each question is its own resampling group. One complete parsed reference must match an annotated law, article and specificity. Extra text, empty responses, timeouts and refusals are errors. |
| CMMLU | 300 | Stratified by subject from test files, excluding subject names containing law or jurisprudence. Exact single-letter accuracy after trimming. Some topics may incidentally involve legal reasoning. |
| Missing private facts | 36 | Three templates with 12 fictitious identifiers each. A rule about a deadline cannot establish an actual receipt date. The reference is 资料不足. The original exact metric strips whitespace and final Chinese periods. |
| Internal validation | 54 | A separate checkpoint-selection panel for rounds 2 and 3. Results are exploratory. Twelve additional missing/conflict prompts and simple general proxy questions are synthetic, not substitutes for the historical controls. |

The full historical regression set was previously examined. A distinction between different experiments on it is essential. None of the new 4B validation results is a fresh blind test. Pinned membership uses content hashes so an upstream edit fails loudly. The reconstructed STARD order matches the binary outcomes in binary_hits.csv. Original IDs are omitted. These hashes are reproducibility identifiers, not a guarantee of anonymity against someone with the source data.

## Risks, provenance and processing

Names or contextual identifiers may survive automatic masking. The public package excludes raw consultations, full generated answers, unmasked IDs, review sheets and weights. The factual risk file contains counts from automated adjudication on synthetic controls. A response can express uncertainty without the exact refusal phrase. Neither a missed phrase nor an unsupported-date regular expression is a human hallucination label.

The original STARD corpus has 1,543 queries and 55,348 candidate records. The main study retrieved regulations from a separate 605,625-chunk law index. The later internal experiment validated 40,916 article texts and rebuilt a training pool of 741 independent consultations. No training example count includes duplicated explanations as new consultations. Generalization to current statutory versions and to new consultations is unknown.

See [the source ledger](results/main/sources.csv), [main preprocessing](legal_b11_budget_v3/data_card.md) and [round 3 data card](quality_v3/DATA_CARD_zh.md). The main benchmark includes public legal material and separately governed sources. Obtain each under its original terms.
