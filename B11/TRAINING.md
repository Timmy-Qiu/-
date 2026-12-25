# Training and configuration map

## Primary matched comparison

The model identifiers, exact revisions and tokenizer fingerprints are in results/main/weights.csv. The initial retriever is BAAI/bge-m3 at 5617a9f61b028005a4858fdac845db406aefb181. The follow-up uses Qwen/Qwen3-Embedding-4B at 5cf2132abc99cad020ac570b19d031efec650f2b. The initial comparison never substitutes follow-up results for its own retriever.

Each job used one shared NVIDIA RTX 6000D. The principal runs used PyTorch 2.15.0, Transformers 5.22.2 and bitsandbytes 0.50.2. See legal_b11_budget_v3/environment.json, requirements.txt in each study folder and legal_b11_budget_v3/configs/protocol.json. NF4 double quantization uses BF16 computation. Text self-attention query and value projections have LoRA rank 8, alpha 16 and dropout 0.05. Vision weights are frozen. The language-model batch accumulates 16 examples, clips gradients at 1 and masks prompt labels. Peak rates for CPT, SFT and GRPO are 1e-4, 5e-5 and 5e-6. AdamW uses a 3% warmup followed by cosine decay. The primary seed is 7. Additional 4B seeds are 17 and 42.

| Path | Construction |
|---|---|
| A, B | Untuned closed model and the same model with three passages |
| M | 3,000 seconds of SFT |
| C | M plus 600 seconds of SFT |
| P, D | 600 seconds of regulatory CPT then 3,000 seconds of SFT |
| E | M plus 600 seconds of GRPO. Four prompts and four samples per prompt, temperature 0.8, KL coefficient 0.04 |
| F | Choose C, D or E on 64 development questions, breaking ties in that order, and reuse the chosen weights with B's retriever |

Inputs use the tokenizer chat template with thinking disabled. Greedy decoding has a 4,096-token context limit and permits 96 new tokens. Exact stage charges include sampling and reference computation. See results/main/stages.csv for phase costs, chains.csv for full paths and cost_by_phase.csv for additional costs. F reuses training. STAGE_RESULTS.csv gives the charge inherited by each path and the extra training cost when M or the chosen weights already exist. Differences on retrieved CMMLU rows include prompt interference. Only closed comparisons against A are used for forgetting.

## Full workstation commands

The original workspace places legal_b11_v2, legal_b11_budget_v3, test1, test2 and test3 as siblings, with the 27B, 0.8B and 4B snapshots respectively under models. The runner uses test1/.venv, the V2 splits, manifests, preprocessed corpora and local index. Retain the original eligibility and split manifests. The private legacy exports and preprocessing caches cannot be reconstructed solely from this repository. The following is the operational sequence for an authorized **separate prepared training workspace**. Do not rerun selection on an existing results directory.

```bash
cd legal_b11_budget_v3
./run schedule preflight
./run schedule smoke
./run schedule resume
./run verify
./run summarize
```

The independent CPU replay in the root README needs none of these training assets. If reproducing training, compare actual effective GPU seconds and token exposure. Time-based paths can end on a different optimizer step.

## Round 3

The 4B extension uses a new pool, seeds 7, 42 and 2026, and a separate environment with bitsandbytes 0.51.0. Its E uses DPO on exact-span pairs. The 697 retained preferences have supported chosen articles and a different article of the same law that lacks the quoted text. No alternative positive serves as a negative. The beta is 0.1 and learning rate 5e-6. The M reference is frozen. Sampling cost is charged to each E comparison and counted only once in the physical total. Quality runs use validation-based early stopping independently of these 3,600-second chains.

The commands below assume the prepared quality_v3 workspace, its env.sh, existing shared resource locks, verified training folds, offline model snapshots and retrieval caches. They are provided as individual examples. The GPU ordinal and free-memory requirement are the first two arguments of slot.py.

```bash
source env.sh
python src/slot.py 0 22000 src/quality.py 4B single 7
python src/slot.py 0 22000 src/quality.py 4B set 7
python src/slot.py 0 23000 src/timed_chain.py 7
python tests/check_training.py
python src/audit_time.py
```

See quality_v3/configs for the protocol and arm registry. The archive contains source and aggregate outcomes for evaluation. It excludes active queues, local credentials, private logs, model snapshots and consultation data.
