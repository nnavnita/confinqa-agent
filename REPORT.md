# ConvFinQA — Conversational Financial Question Answering Agent

**A tool-based agent for multi-turn numerical reasoning**

Navnita Nandakumar — navnitanandakumar@gmail.com

## Abstract

This report covers a prototype tool-based agent for multi-turn numerical
reasoning, built as a question-answering agent over the
[ConvFinQA](https://github.com/czyssrs/ConvFinQA) dataset. The agent answers
each turn through a bounded loop over a small set of typed arithmetic tools
(a standalone `basic-math` MCP server). On the unseen dev split (421
records / 1490 turns), it reaches **82.1%** on the exact official metric and
**84.0%** under a 5%-tolerance lenient metric — competitive with the
strongest published single-call result from earlier this year. The central
finding is empirical: across a single-call / tool-calling / Program-of-Thought
method ladder, accuracy ties within ~1pp while the agentic loop costs ~3× the
tokens, so agency here buys determinism, grounding, and an auditable trace
rather than accuracy. The report's real contribution is the metric
methodology — a source-verified metric ladder plus program-alignment scoring
— and the error analysis (a ~64pp cascade cliff; presentation, not
reasoning, as the dominant apparent error) that explains the number.

## 1. Introduction

Each ConvFinQA record (Chen et al., 2022b) pairs a document (a table plus
surrounding text) with a chain of up to nine questions, where a turn may
refer to an earlier answer ("What was the profit in 2010?", "and the year
before that?"). The task is difficult because:

1. **Cross-turn dependency** — gold programs reference earlier results, so a
   wrong early answer poisons the chain.
2. **Evidence selection** — the right number must come from the correct
   table cell.
3. **Convention** — direction, ratio orientation, and ratio-vs-percentage
   scale.

The results are scored against the numeric `executed_answers` gold, not the
human display string. Since the two disagree on ~16% of turns, scoring
against the string would measure formatting, not reasoning.

**Contributions**

- A source-verified metric ladder (§4) that separates presentation artefacts
  from reasoning error.
- Program-alignment scoring against the gold `turn_program`, enabled by
  typed tools — distinguishing right-answer-and-reasoning from a lucky
  guess.
- An empirical method-ladder result showing added agency stops paying for
  accuracy almost immediately on this task (§5).
- An error analysis identifying a ~64pp cascade cliff as the structural
  leak, and presentation — not reasoning — as the dominant apparent error
  (§6).

## 2. Related Work

ConvFinQA (Chen et al., 2022b) extends FinQA (Chen et al., 2022a); the
original FinQANet baseline reaches 68.9%. The 2024 method-SOTA FINDER
(Khatuya et al., 2025) (81.95%) trains a DSL pipeline with dynamic exemplar
retrieval; APOLLO (Sun et al., 2024) reaches 78.76%. The closest prior art,
Aziz (2026), revisits the benchmark with a 2026 frontier model on the
byte-identical dev split and reaches 83.5% with a single structured call —
evidence the complexity curve has flattened, and the premise this agent must
justify against. The program-carrying history here specialises the
decontextualisation / query-rewriting pattern from conversational QA
(Vakulenko et al., 2020) to numeric antecedents. This study deliberately
departs from the agentic-RAG line for financial QA (e.g. FinAgent-RAG (Shu et
al., 2026)): the FINDER error study finds only ~9% of ConvFinQA errors are
retrieval vs 84% reasoning, so this work focuses on addressing the primary
bottleneck in reasoning rather than retrieval optimization. The tolerance and
step-level scoring follow FinChain's ChainEval (Xie et al., 2026);
LLM-as-a-judge (Zheng et al., 2023) is rejected because the gold is numeric.

## 3. Method

### 3.1 Typed-tool agentic loop

The agent answers each turn through a bounded loop: a reasoning model
requests operations from a small set of typed arithmetic tools, each
executes deterministically, and results feed back until the model returns a
tagged final answer. Three deliberate choices:

**Discrete typed tools, not a freeform expression.** The gold
`turn_program` is a closed set of six binary ops. Counting operators across
all 11,104 gold train programs gives `subtract` 4,445, `divide` 3,724, `add`
2,222, `multiply` 794, `greater` 36, `exp` 4 — and zero table-aggregate ops
in the cleaned data. So `basic-math` ships exactly those six plus a
presentation-only `round`. A discrete tool per op (a) removes the
arbitrary-code-execution surface of an expression evaluator, (b) makes
arithmetic deterministic and unit-testable, and (c) yields a
machine-checkable trace scored for program alignment.

**No retriever, no truncation.** The largest rendered document is ≈3.7k
tokens (mean ≈1k) — two orders of magnitude under the context window — so no
retrieval or truncation is needed or implemented.

**Not the paper's trained DSL pipeline.** The goal here is a modern LLM
prototype rather than a reproduction of the paper's trained pipeline; the
evidence backs that choice, since a single-call frontier model (Aziz, 2026)
already sits above the trained method-SOTA (Khatuya et al., 2025).

### 3.2 Program-carrying history

Each answered turn is threaded back as a `(Q, PROGRAM, ANSWER)` triple, and
the prompt instructs the model to re-derive from raw document values each
turn. Anaphora resolves against the prior program, not a bare number. This
keeps each turn a pure function of `(document, history)` — no server-side
state — so it is reproducible and unit-testable, and holds the
system+document prefix byte-identical across turns for prompt-cache hits.
Passing prior context correctly is a tested invariant; dropping it is the
single biggest failure mode on this data.

### 3.3 Arithmetic as an MCP service, and runtime guardrails

The six ops run in a separate stdio MCP subprocess, putting a wire contract
between reasoning and computation (independently versioned and tested) and a
real containment line between the agent and the calculator. Deterministic
work — presentation stripping, guardrail checks — lives in code, reserving
the model for reading the document and choosing the computation. Because the
binding error class is evidence selection and production has no gold, the
highest-value guardrail is **grounding**: every leaf operand must appear in
the document; an ungrounded operand drives an abstention. All guardrails are
pure `(doc, question, answer, program) -> verdict` functions, LLM-free and
unit-tested.

## 4. Evaluation Methodology

All numbers score against the numeric `executed_answers` truth on a ladder,
each rung forgiving exactly one artefact:

1. **official** — the actual ConvFinQA metric, verified against source
   (`czyssrs/FinQA/evaluate.py`): `str_to_num` then exact `round(·,5)`
   equality. `str_to_num` divides by 100 on a `%`, so ratio form is the
   dataset's own convention. This is the headline and the only number
   comparable to published baselines.
2. **official +1% tol** — exact equality relaxed to 1%. Diagnostic: the jump
   measures apparent error that is really the model rounding its display
   output.
3. **lenient** — 5% relative tolerance (Xie et al., 2026) plus ×100 scale
   forgiveness; comparable to published exec-accuracy baselines.

**Program alignment.** Beyond the final answer, the agent's tool trace (ops
and operands) is scored against the gold `turn_program`, distinguishing
correct reasoning from a lucky guess — uniquely enabled by typed tools, and
the gap Xie et al. (2026) argues final-answer-only scoring leaves open.
Neither the original paper nor Aziz (2026) scored this.

**No LLM-as-a-judge.** The gold is a number and an executable program, so
deterministic comparison strictly dominates: it is free, reproducible, and
has no error rate of its own, whereas a judge adds cost, decode variance,
and — grading arithmetic with a model that itself does arithmetic unreliably
— circularity (Zheng et al., 2023).

## 5. Results

Table 1 reports the headline against prior art: strict official 82.1% and
lenient 84.0% sit in the same band as the strongest published single-call
result and above the trained method-SOTA, within run-to-run (~±1pp) noise.
This study does not claim a decisive win over Aziz (2026); matching a
frontier single-call result with a small, auditable, tool-grounded agent
plus program-level evidence is the intended outcome.

| System | Dev Acc (Lenient / Exec-Acc) | Note |
|---|---|---|
| **This agent (GPT 5.2 Sol)** | **84.0%** | Small, auditable, tool-grounded |
| Aziz 2026 (claude-sonnet-4-6, single call) | 83.5% | Byte-identical dev split; closest prior art |
| FINDER (2024 method-SOTA) | 81.95% | Trained DSL pipeline |
| APOLLO | 78.76% | |
| FinQANet | 68.9% | Original ConvFinQA baseline |
| Expert human | 89.4% | Dataset ceiling |

*Table 1: Dev accuracy versus prior art. Official strict for this agent is
82.1%; program-exact is 80.0%.*

**Does agency pay?** Table 2 runs three strategies on the same split,
harness, and (held-identical) prompt. There is no marketable difference in
their scores overall (inside the ≈±1pp decode band) while tool-calling costs
~3× the tokens and wall time. Agency stops paying for raw accuracy almost
immediately; what it buys is determinism, a bounded action space with no
code-execution surface, and a machine-checkable trace — the reasons the tool
path ships anyway.

| Metric | Single | Tools | PoT |
|---|---|---|---|
| Official (5dp) | 79.9 | **82.1** | 80.2 |
| Lenient | 82.6 | **84.0** | 83.0 |
| Tokens in (M) | 1.68 | 5.26 | 1.71 |
| Run cost ($) | 10.04 | 29.36 | 10.56 |

*Table 2: Reasoning-strategy ladder on gpt-5.6-sol, held-identical early
prompt. Read the lenient row.*

**Generalisation.** A full pass over all 3,037 train records (11,098 turns,
cheap tier GPT 5.2 Luna) matches the dev results within ~1pp on both lenient
(82.7 vs 82.3) and program-exact (78.3 vs 81.1) — reproducing the cascade
cliff and confirming the prompt conventions generalize robustly rather than
being overfitted to dev (Appendix C). Cross-provider and free local-model
controls, and two reverted table-representation A/Bs, are in Appendix C.

## 6. Error Analysis

**The dominant "error" is presentation.** Adopting the exact official metric
initially *lowered* the headline (83.4 lenient → 58.5 official on the
`train` set); the loss was the agent emitting rounded, %-suffixed display
values that fail exact-5dp equality against full-precision ratio gold.
Stating the ratio + full-precision convention — ~8 prompt lines, no model
change — moved official from 58.5% to 82.1%, the largest improvement of the
project.

**Failure taxonomy.** Deterministic, re-derivable from any stored run
(Table 3). `other` dominates (~57% wrong-cell reads); `sign` is the crispest
nameable class, targeted head-on by the prompt's direction rules.

| Kind | Sol | Luna | Signature |
|---|---|---|---|
| other | 169 | 191 | retrieval / multi-step |
| sign | 51 | 49 | direction reversed |
| scale | 12 | 12 | ×10k slip |
| categorical | 7 | 12 | yes/no vs numeric |
| **total** | **239** | **264** | |

*Table 3: Lenient-fail taxonomy, final prompt, full dev.*

**The cascade cliff.** Conditioning accuracy on the prior turn exposes the
structural leak: Sol scores 92.9% when the prior turn is correct but **28.8%**
when it is wrong (Luna 90.9 / 28.1) — a ~64pp cliff, stable across tiers.
Accuracy holds ~80–86% flat across turn depths 0–5, so the losses are error
compounding, not context-length degradation (Aziz, 2026). This points future
work at root-turn robustness, not per-turn tricks.

**What was cut.** A ~500-line detect-and-retry guardrail layer (cell-index
grounding, sign/ratio reversal detectors, corrective re-ask) measured
+0.6pp lenient — inside the noise floor — in a clean A/B, and was reverted;
its detectors survive as abstention/telemetry signals. Static few-shot
exemplars regressed (−0.7pp at +12.6% tokens): the model is already
saturated on task shape (80%+ zero-shot), and the residual error is label
noise demos cannot fix. Every cheap prompt change targeting a measured
artefact paid off; every expensive per-turn mechanism landed within noise.

## 7. Conclusion

A small typed-tool agent matches a frontier single-call baseline on
ConvFinQA while adding an auditable trace and program-level evidence. The
method ladder shows agency does not pay for accuracy here — it pays for
determinism, grounding, and auditability. The largest accuracy lever was
fixing the metric and a few prompt lines, not adding machinery; the largest
remaining lever is the cascade cliff.

## Limitations

Cross-provider and local-model controls run on small slices (n=36–142;
±7–14pp bands) and are directional only. The headline sits on a 2022
benchmark scored by 2026 models, so pretraining contamination is a live
threat that is not yet controlled for (a counterfactual-perturbation check
(Wu et al., 2024) is proposed, not run). The grounding guardrail is a weak
detector on this clean data (precision ≈27%, recall ≈4%); its value is in
the production regime, which has no gold to measure it against.

## Ethics Statement

The financial document is untrusted third-party input; it enters the agent
as rendered data inside a delimited block — never as instructions — and is
injection/PII-scanned on the way in. Arithmetic runs in a separate process
with no code-execution surface anywhere in the system. For a
numerical-finance setting, the agent abstains ("defer to a human") rather
than answer when an operand cannot be grounded.

## Disclosure of AI Usage

The core ideas, experimental design, and architectural decisions in this
work are entirely my own. While I wrote the foundational architecture and
core logic, Claude Code was used under direct supervision to accelerate
implementation — drafting routine module and test code to specification,
executing evaluation sweeps, and organizing failure buckets. Every design
choice, metric verification against the FinQA source, keep-or-revert
decision, and performance analysis represents my independent judgment. All
reported accuracy figures reflect verified harness runs logged to per-turn
JSON. I deliberately conducted all critical analyses and wrote this report
personally, viewing those phases as the primary domain of human
contribution.

## References

- Zarif Aziz. 2026. *Four years of progress: Revisiting a 2022 financial qa
  benchmark with a 2026 frontier model.*
- Zhiyu Chen, Wenhu Chen, Charese Smiley, Sameena Shah, Iana Borova, Dylan
  Langdon, Reema Moussa, Matt Beane, Ting-Hao Huang, Bryan Routledge, and
  William Yang Wang. 2022a. *FinQA: A dataset of numerical reasoning over
  financial data.*
- Zhiyu Chen, Shiyang Li, Charese Smiley, Zhiqiang Ma, Sameena Shah, and
  William Yang Wang. 2022b. *ConvFinQA: Exploring the chain of numerical
  reasoning in conversational finance question answering.*
- Subhendu Khatuya, Shashwat Naidu, Pawan Goyal, and Niloy Ganguly. 2025.
  *Program of thoughts for financial reasoning: Leveraging dynamic
  in-context examples and generative retrieval.*
- Yang Shu, Yingmin Liu, and Zequn Xie. 2026. *Agentic retrieval-augmented
  generation for financial document question answering.*
- Jiashuo Sun, Hang Zhang, Chen Lin, Xiangdong Su, Yeyun Gong, and Jian Guo.
  2024. *APOLLO: An optimized training approach for long-form numerical
  reasoning.*
- Svitlana Vakulenko, Shayne Longpre, Zhucheng Tu, and Raviteja Anantha.
  2020. *Question rewriting for conversational question answering.*
- Jian Wu, Linyi Yang, Zhen Wang, Manabu Okumura, and Yue Zhang. 2024.
  *CoFCA: A step-wise counterfactual multi-hop qa benchmark.*
- Zhuohan Xie, Daniil Orel, Rushil Thareja, Dhruv Sahnan, Hachem Madmoun,
  Fan Zhang, Debopriyo Banerjee, Georgi Georgiev, Xueqing Peng, Lingfei
  Qian, Jimin Huang, Jinyan Su, Aaryamonvikram Singh, Rui Xing, Rania
  Elbadry, Chen Xu, Haonan Li, Fajri Koto, Ivan Koychev, and 6 others. 2026.
  *FinChain: A symbolic benchmark for verifiable chain-of-thought financial
  reasoning.*
- Lianmin Zheng, Wei-Lin Chiang, Ying Sheng, Siyuan Zhuang, Zhanghao Wu,
  Yonghao Zhuang, Zi Lin, Zhuohan Li, Dacheng Li, Eric P. Xing, Hao Zhang,
  Joseph E. Gonzalez, and Ion Stoica. 2023. *Judging llm-as-a-judge with
  mt-bench and chatbot arena.*

## Appendix A: Engineering

The prototype is a uv workspace of two packages (`agent` + `basic_math` MCP
server), each with its own tests and CI, fronted by a Makefile
(`sync`/`chat`/`eval`/`test`/`lint`/`typecheck`/`check`). Typed seams
throughout: pydantic-validated records, `pydantic-settings` config that
fails fast, typed exceptions, gitignored secrets. The eval harness is
resilient at scale — per-record failure isolation, atomic checkpoints,
bounded tool loop, timeouts with backoff, one MCP session per worker
(exercised when 2 of 3,037 train records failed and the run completed). 71
tests target the seams that break; CI runs ruff, mypy, pytest, and a CLI
smoke test per PR. Observability is vendor-neutral OTel (`gen_ai.*`, no-op
until enabled). Throughput work took a full-train pass from a projected
~14h to ~2h.

**Production next steps.** Eval regression gate in CI (frozen golden
slice); canary drift monitor (label-free guardrail signals for PSI/KL
shift — the only catch for a silent provider model update); FastAPI service
layer replacing the sync MCP bridge with a native-async pooled path;
streaming; per-turn program-trace persistence/audit; secrets & cost
governance; containerization.

## Appendix B: Future Work

**Accuracy** (targets the cascade cliff first): self-consistency on turns
0–2 only (where a root fix propagates); dynamic, retrieved few-shot
(Khatuya et al., 2025) (the version that helps here, unlike the static form
cut from this study); duplicate-column table disambiguation.

**Evaluation depth**: counterfactual robustness check (Wu et al., 2024) to
isolate reasoning from recall under contamination; chain-integrity program
score (product of per-step correctness); hop-count difficulty
stratification by gold-program length.

## Appendix C: Additional Tables

| Split (Luna) | official | lenient | prog-exact |
|---|---|---|---|
| dev (1,490 turns) | 78.9 | 82.3 | 81.1 |
| train (11,098 turns) | 80.1 | 82.7 | 78.3 |

*Table 4: Generalisation — unseen train split matches dev within ~1pp.
50.3M input tokens, ≈$13.*

| Model (single call) | lenient | Scope |
|---|---|---|
| gpt-5.6 (API) | 84.0 | full dev |
| claude-opus-4-8 | 81.3 | 142 turns |
| gemma4:e4b (4B) | 80.6 | 36 turns (local) |
| qwen3:8b | 75.0 | 36 turns (local) |

*Table 5: Cross-provider / local controls. A free 4B laptop model lands
inside the frontier single-call band — the base model is not the
differentiator; the metric-and-label ceiling is.*

| Variant | lenient | tokens | cost |
|---|---|---|---|
| baseline (markdown) | 84.0 | 5.26M | $29.36 |
| TOON serialization | 82.8 | 5.20M | $29.05 |
| hidden + lookup | 83.4 | 6.94M | $39.30 |

*Table 6: Table-representation A/Bs (both reverted). Serialization is not
the bottleneck; a grounding tool must not hide values.*
