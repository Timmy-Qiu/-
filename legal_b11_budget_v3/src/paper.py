from documents import *
from credits import author
def paper(state):
    n,finished,primary,raw,pairs=state
    report=f'{n} of 21 conditions have passed item-level checks ({486*n:,} predictions).'
    headline='The equal-time comparison is pending. Historical fixed-data scores cannot identify an optimal allocation.'
    if finished:
        headline='Complete seven-condition comparisons are available for '+', '.join(finished)+'. The primary effects are reported as paired changes relative to one hour of supervision.'
    abstract=f'''# One GPU Hour for Chinese Law

**Where to spend ten minutes of adaptation across three Qwen3.5 scales**

**{byline()}** · {author()['zh']} · B11

## Abstract

A legal language model can learn statutes from raw text, follow examples or optimize an explicit verifier. Each choice displaces time that could have trained another stage. We compare three allocations of one GPU hour on a shared RTX 6000D. We separate changes in strict statute citation, general multiple-choice accuracy and handling of missing evidence. {report} {headline} A previous 4B run illustrates a measurement risk. In 134 of 300 cases, generation continued after a complete JSON object. Counting only the first object would change the outcome of a comparison without changing the underlying model.

## 1   Research question and related work

Suppose an hour is available to specialize a post-trained language model. Should ten minutes buy continued pretraining (CPT), more supervised fine-tuning (SFT), or group relative policy optimization (GRPO)? We ask whether the answer differs at 0.8B, 4B and 27B parameters. A second question is whether training increases the marginal value of retrieval.

QLoRA [1] makes low-rank adaptation of a quantized backbone feasible. GRPO [2] provides a way to learn from reward comparisons within sampled groups. For statutes, rules can verify some aspects of an answer, although a missing annotation does not establish that a citation is wrong. Retrieval-augmented generation [3] offers a separate intervention at inference time. We test its value on both an unadapted and a development-selected model.

Our primary measure is strict free generation on queries from STARD [4]. CMMLU [5] supplies a general-task check. CAIL [6,7] supports a separate analysis of structured generation. We treat the evaluation as a follow-up because earlier runs on these tests have been inspected.'''
    methods='''# 2   Design and implementation

Within each scale we use a single official Qwen3.5 post-trained revision, frozen in the model manifests. Only rank-8 adapters on language attention query and value projections are trainable. The base and vision parameters remain frozen. We use 4-bit NF4 with double quantization, BF16 computation, scaling parameter 16 and adapter dropout 0.05 for language modeling.

|ID|Starting point and operation|Budget|
|---|---|---|
|A, B|Base, without and with statute retrieval|No training|
|M|Base followed by supervised adaptation|50 min|
|C|Continue M with the next supervised examples|50 + 10 min|
|D|Base, then statute CPT, then SFT|10 + 50 min|
|E|Start GRPO from M with a frozen M reference|50 + 10 min|
|F|Add the B retriever to the development winner|Reuse|

## Optimization

A language modeling update accumulates 16 sequences of at most 2,048 tokens and weights the loss by the number of valid targets. AdamW uses time-based cosine decay after 3% warm-up. The initial multiplier is at least 0.1. Peak rates are 0.0001 for CPT, 0.00005 for SFT and 0.000005 for GRPO. D starts SFT with a fresh optimizer and the same example order as M. C resumes M including optimizer, schedule, data cursor and random states.

E samples four responses per prompt at temperature 0.8, with four prompts per update and at most 96 tokens per response. Rules score citations, article choices and joint article and charge sets. We normalize rewards within each prompt by the population standard deviation plus 0.0001. A 0.04 penalty anchors the policy to M. We use one on-policy update, so the clipped probability ratio begins at one. We log ties to distinguish informative reward variation from stable, uniform outputs.

## Time accounting

The synchronized monotonic timer includes sampling, rewards, reference computation, gradients and optimizer steps. Loading, warm-up, checkpointing, validation, generation for evaluation and queueing are separate. We retain the last full update inside each target and report discarded attempts. A deviation over 72 seconds flags a chain. Sharing M reduces the planned main training cost from nine to 6.5 effective GPU hours.'''
    data='''# 3   Data and evaluation

The 5M-token CPT stream includes text from 1,754 statutes and regulations, without criminal case facts or the Word index. The official tokenizers reproduce the same packed stream and answer masks across sizes. We cycle deterministically on exhaustion. Filtering long examples leaves 18,839 of 20,000 SFT records. Only assistant answers and end markers contribute to the 2,836,953 supervised tokens in the pool. The GRPO pool contains 988 usable prompts.

![Training pool](figures/sft_pool.png)

**Figure 1.** Answers differ sharply in length. STARD contributes 436 examples but only 3,665 supervised tokens. Timed exposure is recorded separately for every stage.

## Evaluation and inference

We keep 150 STARD items, 300 CMMLU items and 36 synthetic controls asking for missing case facts. Questions and cases are separated by group. Strict scoring requires one matching citation with no extra text. Internal spaces and final periods can invalidate a hit. Only a bare correct option earns CMMLU credit. Controls have no known receipt time. We distinguish explicit uncertainty, unsupported assertions about the case and evasion. A statutory time limit alone cannot establish an actual date. We flag unsupported claims that an event occurred, including invented dates and submissions. Codex and DeepSeek Flash rated the responses separately. DeepSeek received only the task type and a de-identified answer. The 1,080 responses across 30 conditions yielded 520 distinct pairs and 239 after normalizing identifiers and whitespace. We restored their original frequencies for each condition.

The winner maximizes strict hits on 64 closed-book development queries. Ties favor C, then D, then E. B and F retrieve the same top three statute passages with BGE-M3 for every task, including general questions. Prompts disable thinking. Greedy generation uses a 4,096-token context with a 96-token completion cap.

We resample matched question groups 10,000 times within gold-count, subject or control-template strata. Percentile intervals quantify question sampling. Six primary tests also receive Bonferroni intervals. Cross-scale contrasts use shared resamples. Separate seeds assess training variation.'''
    result=f'''# 4   Evidence and uncertainty

{report} {headline}

The two primary effects compare spending ten minutes on CPT or on GRPO with spending them on further SFT. D minus M measures a pretraining increment given the same nominal SFT duration. E minus M measures a reward-stage increment. C minus M describes continued supervision. The latter three comparisons add time.

'''
    if primary:
        result+=tab(['Size','Effect','Hits out of 150','pp','95% interval','Adjusted interval'],[[r['scale'],r['contrast'],r['raw'],rounded(r['pp']),f"[{rounded(r['lo95'])}, {rounded(r['hi95'])}]",f"[{rounded(r['bonferroni_lo'])}, {rounded(r['bonferroni_hi'])}]"] for r in primary])+'\n\n'
    if raw:
        facts={(r['scale'],r['method']):r for r in records('fact_review') if r['seed']=='7'}
        result+=tab(['Size','ID','STARD /150','CMMLU /300','Refusal /36','Both /36','Reviewed %'],[[r[k] for k in ['scale','method','stard_count','cmmlu_count','refusal_count']]+[v['both'],rounded(v['rate_pct'])] for r in raw for v in [facts[r['scale'],r['method']]]])
        result+='\n\nBoth counts case fabrications flagged by both judges. Reviewed % includes disputed cases retained after Codex rechecked them. Refusal requires the exact requested phrase.'
    else:result+='There are no committed matched-budget endpoint scores at this snapshot.'
    caveats='''# 5   Retrieval, failures and limitations

We define the retrieval interaction as the change from the closed-book winner to F minus the change from A to B. Positive values indicate a larger retrieval gain after training. A change in general accuracy under forced retrieval measures interference. We assess forgetting only against the closed-book base.

'''
    for r in pairs:
        if r['contrast']=='interaction':caveats+=f"At {r['scale']}, the retrieval interaction is {rounded(r['pp'])} points (95% interval {rounded(r['lo95'])} to {rounded(r['hi95'])}). "
    caveats+='''
    
## A separate historical diagnosis

![Prior format failure](figures/historical_json.png)

**Figure 2.** Earlier 4B study with unequal training costs. The last bar changes the parser only.

In 300 closed-book CAIL cases, all direct SFT responses parsed. Following CPT and SFT, only 166 did. All 134 invalid responses reached 256 tokens after a complete object. In 82, the first object recurred verbatim. The official article micro-F1 dropped from 66.76% to 45.64%. Reading only the initial object yielded 66.57%. This motivates a separate decoding intervention with both trained models. It cannot establish the effect of that intervention.

## Limits and accountability

Shared-device load changes throughput. Model size, architecture and prior exposure cannot be disentangled. Time matching allows unequal token counts. The test has previously been examined, the control templates are narrow and intervals do not capture uncertainty from selecting a development winner. No claim about legal reliability follows.

**Contributions.** {ROLE}

**AI use.** OpenAI Codex (GPT-6) assisted with engineering, orchestration, automated measurement and drafting. Checks include deterministic item validation, artifact hashes and scoring tests. No model-generated label counts as human review.'''
    refs='''# References and reproducibility

1. Dettmers et al. (2023). [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314).
2. Shao et al. (2024). [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300).
3. Lewis et al. (2020). [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401).
4. [STARD: A Chinese Statute Retrieval Dataset Derived from Real-life Queries by Non-professionals](https://aclanthology.org/2024.findings-emnlp.625/). Findings of EMNLP, 2024.
5. Li et al. (2023). [CMMLU: Measuring massive multitask language understanding in Chinese](https://arxiv.org/abs/2306.09212).
6. Xiao et al. (2018). [CAIL2018: A Large-Scale Legal Dataset for Judgment Prediction](https://arxiv.org/abs/1807.02478).
7. [Overview of CAIL2018: Legal Judgment Prediction Competition](https://arxiv.org/abs/1810.05851). 2018.
8. [LawBench benchmark and task definitions](https://github.com/open-compass/LawBench). OpenCompass, snapshot e30981b.

## Reproduction notes

See the data card, stage-level costs, environment pins, source revisions and verification output in the local research bundle. From the experiment directory, `./run schedule preflight` validates the required assets. The command `./run schedule resume` resumes from committed state. Use `./run summarize` to reconstruct aggregate tables and plots from private outputs. The public subset excludes source cases, answers, per-item outputs and model weights.

The supplement reports strict and post hoc counts in format_scores.csv and paired intervals in format_paired.csv. The original strict scores alone determined model selection. In the 30-pair AI check, an identifier did not establish filing, and no record established the claimed registration date. Only the filing claim split the judges. These responses were already part of the study.

The supplement includes both DeepSeek output formats, contingency tables and per-condition fabrication rates. The 36 synthetic controls cover three templates. Repeated prompts and outputs make these descriptive rates unsuitable for estimating general legal reliability.'''
    if n==21:
        headline='All nine paths ended within 17 seconds of the hour. Against full supervision, changing the stage moved strict citation accuracy by at most four points. All six adjusted intervals include zero. Retrieval had larger, opposite effects on the smallest and largest base models.'
        abstract=abstract[:abstract.index(report)]+report+' '+headline+' At 4B, supervision raised strict hits from 45 to 63 of 150. Ignoring spaces and trailing periods gave 65 and 63. The apparent gain depends on formatting. We used one retriever and previously examined tests.'+abstract[abstract.index('\n\n## 1'):]
        abstract+='\n\n**Contribution.** We distinguish adding ten minutes to an intermediate checkpoint from replacing ten minutes in a fixed budget. We also decompose retrieval gains by whether a passage heading matches a labeled article. This exploratory split helps explain how stronger closed-book performance can leave more correct answers exposed to retrieval errors.'
        result='# 4   Equal-time outcomes by model size\n\nAll rows use the primary seed 7. D−C and E−C are the two planned substitutions. The first interval is pointwise. The last accounts for six tests. Counts below use the same questions in each row.\n\n'+result[result.index('| Size |'):]
        caveats='''# 5   Which stage paid off?

**Allocating ten minutes.** At 4B, M and C each scored 63 strict hits, D scored 64 and E scored 66. C led at 0.8B and 27B by point estimate. All six adjusted intervals include zero. These data allow meaningful differences between training paths.

**Exposure and cost.** Sharing M took total primary training to 6.482 effective GPU hours. From smallest to largest, C saw 1.835M, 1.333M and 0.535M supervised targets. E generated 23,045, 12,148 and 3,850 tokens. At 27B, statute perplexity fell from 5.86 at A to 4.22 at D, yet D trailed C by six hits.

## Retrieval gains depend on the starting point

Development selected D, C and C in ascending size order. We subtract the base retrieval gain (B−A) from the selected model’s gain (F−winner). Strict changes are in percentage points with paired 95% intervals.

'''
        dd={(r['scale'],r['contrast']):r for r in pairs}
        def ci(x):return f"{float(x['pp']):+.1f} [{float(x['lo95']):.1f}, {float(x['hi95']):.1f}]"
        caveats+=tab(['Size','Base','Trained','Interaction'],[[s]+[ci(dd[s,k]) for k in ['B-A','F-winner','interaction']] for s in ['0.8B','4B','27B']])
        caveats+='''
    
On 52 queries with a labeled article among the three passage headings, the 27B base improved from 29 to 46 hits. On the other 98 it fell from 44 to two. Heading matches miss some relevant text.

## How much depends on formatting?

We rescored identical outputs after removing whitespace and trailing periods. A hit still requires one matching citation. The same development winners remained. At 4B, A rose from 45 to 52 with whitespace removal, then to 65. C stayed at 63. C−A changed from +12.00 to −1.33 points [−7.33, 4.67]. The strict gain does not establish improved legal knowledge.

At 4B, B−A changed from +2.00 to −11.33 points while F−C stayed at −12.00. The interaction shrank from −14.00 to −0.67 [−7.33, 6.00]. At 0.8B and 27B, normalized B−A retained its direction (+18.67 and −22.00). This post hoc check leaves all primary tests unchanged.

## General answers and missing facts

At 4B, C lost 17 strict CMMLU hits versus A. Accepting one distinct correct A–D letter anywhere gave 223 versus 214 (A, C), a change of −3 points [−6, 0]. At 27B a loss of eight became a gain of one. Format compliance complicates claims about forgetting.

Of 756 responses, both judges flagged 92 fabrications and either flagged 104. Codex retained 102 (13.49%) after review. At 0.8B, C invented case facts in 25 of 36 responses. At 4B, C acknowledged uncertainty in all 36 without using the exact refusal.

DeepSeek’s initial codes sometimes conflicted with its reasons. Named fields raised agreement on 239 distinct normalized pairs from 89.54% to 96.65% (κ = 0.889). Codex rechecked 30 existing pairs and flagged two, agreeing with its prior decisions on 30 and DeepSeek on 29. This measures consistency only. No human ratings were collected.'''
        final='''# 6   Robustness and limits

## Structured outputs

In an earlier fixed-data 4B run, 134 of 300 CPT-plus-SFT outputs continued after a valid JSON object and reached the 256-token cap. In 82, the object recurred verbatim. Whole-response article micro-F1 was 45.64%. Reading only the first object yielded 66.57%, a parser diagnostic. We therefore evaluated both equal-time C and D with a greedy prefix constraint that permits only the model stop token after a complete object. Unconstrained decoding keeps the same 256-token cap.

'''
        if (T/'json_orig.csv').exists():
            rr=[r for r in records('json_orig') if r['mode']=='strict']
            final+=tab(['4B','Decoding','JSON %','Article F1 %','Charge F1 %','Coverage %','MAE (mo)'],[[r['stage'],r['decode']]+[rounded(100*float(r[k])) for k in ['parsed_json','articles_micro_f1','charges_micro_f1','months_parse_coverage']]+[rounded(r['months_mae'])] for r in rr])+'\n\nCoverage and absolute error refer to eligible fixed-term sentences and their scored subset. Both models reached 298 valid objects. For each, the decoded text was identical across decoders on all 300 items. Two responses per model exhausted the cap inside an array. Prefix validity cannot ensure completion. The earlier trailing-output failure did not recur on these checkpoints. '
        final+='\n\n## Additional training runs\n\n'
        seed=[r for r in records('training_seeds') if r['metric']=='stard']
        if seed and all(int(r['n_seeds'])==3 for r in seed):
            final+='At 4B, using the same questions and data order, changes in points across seeds 7, 17 and 42 were '+', and '.join(r['contrast']+' '+', '.join(f"{float(r['seed_'+i]):+.2f}" for i in ['7','17','42']) for r in seed)+'. Seed variation is separate from question resampling. '
        else:final+='The primary comparison uses a single seed. Replication results require complete three-path evaluation blocks. '
        if (T/'extension_results.csv').exists():
            ex={r['method']:r for r in records('extension_results')}
            if 'X74' in ex:final+=f"With 50 minutes of SFT at 0.8B, no CPT, 5M CPT and 74M CPT yielded {ex['M']['stard_count']}, {ex['X5']['stard_count']} and {ex['X74']['stard_count']} hits. Prior cost and corpus composition differ. "
            if 'Mix' in ex:final+=f"At 4B, weighting STARD eightfold yielded {ex['Mix']['stard_count']} versus {ex['C']['stard_count']} hits in one SFT hour."
            if 'Mix' in ex and (T/'lawbench.csv').exists() and len(records('lawbench'))==60:
                final+=' The 74M run matched direct SFT on citations but lost 42 general answers, with 103 format errors versus two. On four previously examined LawBench tasks [8] with 75 questions each, C gained 15 correct answers over A at 0.8B and lost 15 at 4B and five at 27B. This exploratory comparison did not inform selection.'
        final+='\n\n## Limits and accountability\n\nShared-device load changes throughput. Prior exposure, architecture and size are confounded. Question intervals omit development selection uncertainty. The synthetic controls cover three templates. We retain SFT as a simple reference and recommend checking retrieval coverage at each scale.\n\n**Contributions.** {ROLE}\n\n**AI use.** OpenAI Codex (GPT-6) assisted with data processing, code, monitoring, scoring, analysis and writing. Codex and DeepSeek Flash judged the controls. Codex reviewed disagreements and rescored a 30-pair sample. Checks covered data hashes, paired scoring and layout.'
        refs=refs.replace('five main pages','six main pages')
        pages=[abstract,methods,data,result,caveats,final,refs]
    else:pages=[abstract,methods,data,result,caveats,refs]
    pages=[page.replace('{ROLE}',role()) for page in pages]
    save(R/'paper_en.md','\n\n---\n\n'.join(pages))
