# Checking a proposed passage set closes the utility gap more reliably than it improves the answer

Wenzhang Du · v1.2.0 · 2026-12-01

[Download the report PDF](report.en.pdf)

A passage set can make a known answer more likely and still make the model say something else. On 180 held-out questions, supplementing nine reference-answer scores with one check when needed reduced mean normalized regret from 0.213 to 0.162 at 9.61 calls. Against the best context already measured, greedy-answer token F1 changed by +0.006 (paired 95% interval −0.003 to +0.015). The added call helps choose a context by the offline scoring rule. Its benefit to the answer is less certain.

## Why scoring the Arthur passages changes the selection

CARROT studies how to choose and order chunks under a retrieval budget. Here the budget counts calls to the model that scores a context using the reference answer. Keeping the candidate pool and that score fixed makes a narrower question testable. Once a selector has proposed a combination, how much does it gain by measuring the proposal before committing to it?

In a MuSiQue question about the actor who plays King Arthur in Once Upon a Time, the biography of Liam Garrigan scores 0.918 by itself. Adding the King Arthur passage looks attractive from the individual scores (predicted utility 1.574). Scoring the pair yields only 0.206, in nats per reference-answer token relative to the empty context. The checked selector keeps the biography.

1. **Read the initial scores**  Score the empty context and eight singletons. The biography, passage 1, is the best measured context.  `BO9  {1}  →  U = 0.918`

2. **Use P1 to propose a set**  The additive rule selects the biography and the King Arthur passage, using their singleton gains.  `P1  {1, 5}  →  A = 1.574`

3. **Measure the new pair**  The measured pair falls below the measured biography. The policy returns the biography after ten target calls.  `U({1, 5}) = 0.206  <  0.918  →  {1}`

Mistral gives an exact-match answer with both passages. With the higher-scoring biography alone its token F1 is 0.444. Keeping both measurements, the selection score and the decoded answer, makes this disagreement visible.

## What one extra observation guarantees

For context S, let ℓ(S) be the mean log probability of the reference tokens given the question, the canonically ordered passages and the preceding reference tokens. Its utility is U(S) = ℓ(S) − ℓ(∅). A model call measures one such context. The reference is available to this offline evaluator.

The first nine observations score the empty context and each of eight single passages. The measured baseline returns the highest of the nine. The additive selector sums the individual passage gains and maximizes that prediction over the 93 sets containing at most three passages, including the empty set.

When that proposal is new, the checked selector measures it and compares it with the previous best. Taking the maximum over these observations guarantees at least the measured utility of either choice. A combination still outside the measured set can beat both. The full pool is revealed to the evaluator only after the choice.

## The extra check lowers regret against both nine-call baselines

Each of the 180 held-out questions contributes two candidate pools and four generators, giving 1,440 matched settings. Regret is the utility lost against the best feasible set, divided by a scale fixed in calibration. At nine calls the measured baseline averages 0.213 and the unchecked additive proposal 0.272. The proposal wins in 324 settings, loses in 552 and ties in 564.

Only 876 settings require another call. The checked choice averages 0.162 regret. Its paired difference from the measured baseline is −0.051 (95% interval −0.078 to −0.031) and from the unchecked proposal −0.109 (−0.138 to −0.085). The intervals resample entire questions, preserving all eight measurements within each.

![Mean normalized regret is 0.213 for BO9, 0.272 for P1, and 0.162 for P1 plus one check.](figures/mean-regret.png)

The checked proposal (9.61 calls) has the smallest mean regret of the three policies. Lower values mean a smaller gap to the best feasible set, using the known reference answer on 180 held-out questions.

[Source](https://github.com/dqswordman/rag-decision-sufficiency/blob/v1.0.0/reference/results/selection_overall.csv)

On the generated answers, checking gains 0.038 token F1 over adopting the proposal unchecked (0.020 to 0.056). Against the measured baseline the gain is 0.006 (−0.003 to +0.015). The choice of baseline changes what can be claimed about answer quality.

Three policies with up to three passages per answer. Calls count target-model scores per setting. Token F1 and exact match score the greedily decoded answers on a 0–1 scale.

| Policy | Mean utility calls | Normalized regret ↓ | Token F1 ↑ | Answer EM ↑ |
| --- | --- | --- | --- | --- |
| Best measured (BO9) | 9.00 | 0.213 | 0.586 | 0.444 |
| Additive (P1) | 9.00 | 0.272 | 0.554 | 0.422 |
| P1 + one check | 9.61 | 0.162 | 0.592 | 0.453 |

[Source](https://github.com/dqswordman/rag-decision-sufficiency/blob/v1.0.0/reference/tables/table_primary.tex)

![Paired differences for normalized regret and token F1. The one-check F1 interval against BO9 includes zero.](figures/paired-effects.png)

Read each row against its own zero. Checking improves regret against both baselines. For generated-answer F1 the 95% interval clears zero against the unchecked proposal and crosses zero against the best measured context.

[Source](https://github.com/dqswordman/rag-decision-sufficiency/blob/v1.0.0/reference/tables/table_paired.tex)

First policy minus second. The 95% intervals resample questions and keep each question’s pools and generators together.

| First policy minus second | Normalized regret Δ | Token F1 Δ | Answer EM Δ |
| --- | --- | --- | --- |
| Additive (P1) − Best measured (BO9) | +0.059 [+0.025, +0.092] | −0.032 [−0.051, −0.014] | −0.023 [−0.044, −0.001] |
| P1 + one check − Best measured (BO9) | −0.051 [−0.078, −0.031] | +0.006 [−0.003, +0.015] | +0.009 [−0.001, +0.021] |
| P1 + one check − Additive (P1) | −0.109 [−0.138, −0.085] | +0.038 [+0.020, +0.056] | +0.032 [+0.013, +0.051] |
| Adaptive fit − Best measured (pairs) | +0.091 [+0.066, +0.122] | −0.034 [−0.051, −0.017] | −0.021 [−0.040, −0.002] |

[Source](https://github.com/dqswordman/rag-decision-sufficiency/blob/v1.0.0/reference/tables/table_paired.tex)

## An optimal context can still produce a wrong answer

Asked when the artist who painted A Burial at Ornans was born, Qwen assigns 3.953 to the painting passage and 4.491 to the proposed trio. The trio is the measured optimum and survives the check. Both generated answers have zero token overlap with the reference.

![The measured proposal beats the initial best in MuSiQue case A, while the initial best beats the measured proposal in case B.](figures/utility-examples.png)

Green marks the context kept after checking. For Ornans (A, Qwen, 2hop__107905_110222), the three-passage proposal survives. For King Arthur (B, Mistral, 2hop__10620_49084), the check returns to the biography. Each panel has its own utility scale.

[Source](https://github.com/dqswordman/rag-decision-sufficiency/blob/v1.0.0/data/m8_raw_mean_logprobs.csv)

The Arthur and Ornans cases come from the retrieval-built pools. Among proposals with multiple passages, regret improved by at least 0.05 over the measured baseline in 105 settings and worsened by at least 0.05 in 185. The examples are closest to the median effect in their respective groups.

Selected contexts and archived answer scores. Passage positions are 1-based.

| Case | Policy | Passage positions | Measured utility | Token F1 | Answer EM |
| --- | --- | --- | --- | --- | --- |
| A | Best measured (BO9) | 6 | 3.953 | 0.000 | 0 |
| A | Additive (P1) | 4, 5, 6 | 4.491 | 0.000 | 0 |
| A | P1 + one check | 4, 5, 6 | 4.491 | 0.000 | 0 |
| B | Best measured (BO9) | 1 | 0.918 | 0.444 | 0 |
| B | Additive (P1) | 1, 5 | 0.206 | 1.000 | 1 |
| B | P1 + one check | 1 | 0.918 | 0.444 | 0 |

[Source](https://github.com/dqswordman/rag-decision-sufficiency/blob/v1.0.0/data/generation_context_scores.csv)

## At equal cost, returning a measured set beats refitting the predictor

A second policy measures selected passage pairs and uses their excess over the singleton sum to fit interaction terms. Comparing that model with the best context already seen on the identical search isolates what the extra measurements buy. Both policies average 11.43 calls.

Returning the fitted winner gives regret 0.213. Returning the measured winner gives 0.122, a difference of 0.091 (0.066 to 0.122). Spending a further check on the fitted proposal brings regret to 0.109 at 11.94 calls.

Pair measurements at the three-passage budget. Dashes indicate answer scores were not evaluated for these controls.

| Policy | Mean utility calls | Normalized regret ↓ | Token F1 ↑ | Answer EM ↑ |
| --- | --- | --- | --- | --- |
| Adaptive fit | 11.43 | 0.213 | 0.557 | 0.429 |
| Best measured (pairs) | 11.43 | 0.122 | 0.590 | 0.450 |
| Adaptive + one check | 11.94 | 0.109 | 0.590 | 0.455 |
| Random pairs | 11.43 | 0.277 | — | — |
| Hashed subsets | 11.43 | 0.377 | — | — |
| All-pairs fit | 37.00 | 0.271 | 0.538 | 0.402 |

[Source](https://github.com/dqswordman/rag-decision-sufficiency/blob/v1.0.0/reference/tables/table_primary.tex)

At the same mean budget, hash-ordered pairs and subsets give regret of 0.277 and 0.377. Measuring all 28 pairs raises the budget to 37 calls and yields 0.271 for the all-pairs fit. Extra measurements help when their results can change the selected set.

## An interaction matters when it reverses the order of contenders

With at most three passages, 34.7% of eligible additions have a materially negative marginal utility and 45.2% of eligible second differences are materially positive under the paper’s fixed threshold. These counts describe the shape of the score surface.

Material interactions averaged over the eight-passage settings

| Feasible domain | Negative marginal | Positive second difference |
| --- | --- | --- |
| Up to 3 passages | 34.7% | 45.2% |
| Up to 4 passages | 32.5% | 39.3% |
| Full eight-passage cube | 31.2% | 35.4% |

[Source](https://github.com/dqswordman/rag-decision-sufficiency/blob/v1.0.0/reference/results/geometry_overall.csv)

Write U = A + I, where A sums the singleton utilities. A challenger can overtake the additive winner only if its advantage in residual I exceeds the winner’s lead in A. This condition explains why even a large interaction away from the leading sets may leave the decision unchanged.

## Wider pools leave more unmeasured alternatives

Truncating the same pools to four, six and eight candidates gives checked regret of 0.074, 0.126 and 0.162. The passage budget remains three. The measured baseline has higher mean regret at each width.

A separate expansion kept the first eight positions and appended four on 20 MuSiQue questions with two generators. At width 12 the checked policy reaches 0.227 at 13.80 calls versus 0.275 at 13.00 for the baseline (paired difference −0.048, interval −0.099 to −0.017). This extension has 40 matched settings.

Matched MuSiQue expansion. Values are mean regret (mean target calls).

| Policy | 8 candidates | 12 candidates |
| --- | --- | --- |
| Best measured (base) | 0.252 (9.00) | 0.275 (13.00) |
| Additive (P1) | 0.295 (9.00) | 0.378 (13.00) |
| P1 + one check | 0.172 (9.75) | 0.227 (13.80) |
| Adaptive fit | 0.304 (12.82) | 0.331 (17.38) |
| Best measured (pairs) | 0.168 (12.82) | 0.184 (17.38) |

[Source](https://github.com/dqswordman/rag-decision-sufficiency/blob/v1.0.0/reference/results/extension_summary.csv)

## Scope of the offline comparison

HotpotQA, 2WikiMultiHopQA and MuSiQue each contribute 60 held-out questions. One pool includes annotated support and fills the rest by dense retrieval. The other fuses sparse and dense retrieval ranks. Four generators score the same passage representations. Question-level bootstrap intervals keep both pools and all four generators together.

The reference answer supplies the scoring signal. An online system would need another signal available before answering, and a test of the decisions it makes with it. Call counts measure scoring work in contexts. Passage lengths and decoding also affect elapsed time.

## Replay the decision for one question

The example prints the proposed and retained contexts for the Arthur question, together with their answer scores. Use --case ornans to replay the checked trio. The versioned archive supplies the complete scores for recomputing the aggregate comparisons.

~~~sh
git clone --depth 1 https://github.com/dqswordman/rag-decision-sufficiency.git
cd rag-decision-sufficiency
python code/inspect_case.py
~~~

[Full reproduction guide](https://github.com/dqswordman/rag-decision-sufficiency/blob/main/docs/reproduction.md) · [Table-to-output map](https://github.com/dqswordman/rag-decision-sufficiency/blob/main/docs/result-map.csv) · [Download tagged source ZIP](https://github.com/dqswordman/rag-decision-sufficiency/archive/refs/tags/v1.0.0.zip) · [Verification record](https://github.com/dqswordman/rag-decision-sufficiency/releases/download/v1.0.0/reproduction_report.json)

## References and materials

- [Release and verification record](https://github.com/dqswordman/rag-decision-sufficiency/releases/tag/v1.0.0)
- [Main results table](https://github.com/dqswordman/rag-decision-sufficiency/blob/v1.0.0/reference/tables/table_primary.tex)
- [Paired comparisons](https://github.com/dqswordman/rag-decision-sufficiency/blob/v1.0.0/reference/tables/table_paired.tex)
- [Data provenance and reuse](https://github.com/dqswordman/rag-decision-sufficiency/blob/v1.0.0/DATA_PROVENANCE.md)
- [Archived answer scores](https://github.com/dqswordman/rag-decision-sufficiency/blob/v1.0.0/data/generation_context_scores.csv)
- [Evaluation protocol](https://github.com/dqswordman/rag-decision-sufficiency/blob/v1.0.0/data/revision_protocol.json)
- [Policy replay and example selector](https://github.com/dqswordman/rag-decision-sufficiency/blob/v1.0.0/code/replay.py)
- [Matched pool sizes and prefixes](https://github.com/dqswordman/rag-decision-sufficiency/blob/v1.0.0/reference/tables/table_pool.tex)
- [Interaction diagnostics](https://github.com/dqswordman/rag-decision-sufficiency/blob/v1.0.0/reference/tables/table_geometry.tex)
- [CARROT, cost-constrained context selection and ordering](https://arxiv.org/abs/2411.00744)
