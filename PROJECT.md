# Sapien at the SF AI Research Hackathon

[Project overview](README.md) · [Comparison by seed](results/wi_xfam/table.md) · [Recalculate the difference](scripts/compare_graft.py)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/banner-dark.png">
  <img src="docs/img/banner-light.png" alt="Sapien: build models from the parts of open models">
</picture>

Sapien builds models from the parts of open models. Agents read the weights of open models, guess which parts hold a skill, test each guess against random controls, and file the parts that pass into a library. A compiler then joins parts into a base model, or cuts a large model down to the parts one skill needs, and trains only small connectors at the seams. Every attempt, pass or fail, is logged and shared through past.dev. Grafting a slice of Qwen2.5-14B into Llama-3.2-1B lifts its MMLU score from 44.6 to 59.8. In a matched comparison (same training pool and step budget, with 600 graft steps used for alignment), a Qwen2.5-7B graft reaches 59.6 against 51.1 for full fine-tuning of the host. Cutting Qwen3-30B-A3B to half its experts keeps its HumanEval score within 4 points at half the memory.

Built at the SF AI Research Hackathon, hosted by Iterate at Wefunder, San Francisco, 14 to 15 November 2026.

| <a href="https://exa.ai"><img src="docs/img/logos/exa.png" alt="Exa" height="48"></a> | <a href="https://past.dev"><img src="docs/img/logos/pastdev.png" alt="past.dev" height="48"></a> | <a href="https://modal.com"><img src="docs/img/logos/modal.png" alt="Modal" height="48"></a> | <a href="https://openai.com"><img src="docs/img/logos/openai.png" alt="OpenAI" height="48"></a> |
|:---:|:---:|:---:|:---:|
| **Exa**: benchmark research and literature priors | **past.dev**: memory for mining, parts discovery and compiling | **Modal**: all mining, compiling and serving | **OpenAI**: models for the agents |

## Results at a glance

| Result | Slice grafted | Number |
|---|---|---|
| Llama-3.2-1B + grafted slice, MMLU held-out | Qwen2.5-14B L7-34 | **59.8** (base 44.6, LoRA 45.6) |
| Same host, matched comparison against full fine-tuning | Qwen2.5-7B L4-20 | **59.6** (full FT 51.1, scrambled donor 50.3) |
| Math graft on AQuA, Llama-3.2-1B host | Qwen2.5-Math-7B L4-20 | **52.0** (LoRA 34.5) |
| MMLU in Spanish after English-only training, Llama-3.2-1B host | Qwen2.5-14B L7-34 | **52.8** (base 37.8, LoRA 38.0) |
| Cross-family part, share of its own skill kept inside Llama-3.2-1B | Qwen2.5-7B L10-20 | **89.6%** (1.1% before alignment) |
| Qwen3-30B-A3B cut to 64 of 128 experts: HumanEval, weight memory | none (experts removed) | **88.4** at **29.9 GiB** (full: 90.2 at 56.9 GiB) |
| Parts that passed the mining gate | | **1,369** from **35** models (another 20 rejected) |

## Motivation

Fine-tuning changes every weight of one model to teach it a skill that some other open model already has. Thousands of open-weight models exist, and each one is better or has unique skills stored in legible areas of activation. Specific MoE experts handle science for example, some layers carry recall or thinking skills, some heads move information across positions. Sapien builds on Weight-Space Programming ([Sparks of Weight-Space Programming, 2026](https://rikiyat.github.io/blog/weight-space-programming/)) and applies it to model grafting: instead of retraining a model for a skill, find the parts that already hold it and reuse them.

## Questions we explored
1. **Grafting.** Can a slice of a large model, added to a small one, make the small model better than fine-tuning it?
2. **Mining.** Can agents find parts that hold a measurable skill in any model, at any size, with controls that rule out noise?
3. **Compiling.** Can parts from a different model family, with a different tokenizer, run inside a host and keep working?
4. **Shrinking.** Can a frontier model compress an open-source model by reading its weights: find the parts that hold one skill, delete the rest, and keep that skill at a fraction of the size?

## What it does

Sapien turns a plain-language request ("a coding model at half the memory", "a 2B model that reads contracts") into one model built from the parts of existing models.

1. **Mine.** Agents read the weights of open models and name the parts that hold a skill. 1,369 parts from 35 models pass the gate, and the library profiles 76 models from 0.35B to 235B.
2. **Test.** Each part is switched off and every skill rescored. It is kept only if its own skill drops at least 15% on held-out text and more than for five random parts of the same size.
3. **Plan.** Sapien drafts a "Frankenstein" model for the task: a base plus parts, under limits on size, compute per token and heal time. An Exa agent picks the benchmarks to target.

<table><tr>
<td width="50%"><img src="docs/img/fig-mine.png" alt="Mining stages"><br><sub>Mining a model, stage by stage</sub></td>
<td width="50%"><img src="docs/img/fig-spec.png" alt="Exa benchmark research"><br><sub>Exa finds the benchmarks for a request</sub></td>
</tr></table>

4. **Compile.** A swarm of agents, or a person on a canvas, places the parts; each result steers the next choice (for example, a Qwen2.5-7B slice only helps once it runs past layer 15).
5. **Heal.** A short training pass fits the parts in. Only the connectors train, about 14M parameters for a 7B donor slice.
6. **Evaluate.** Every build is scored on a held-out split against the base, a LoRA of the same trainable size, the connector alone, and random parts of the same size.

<table><tr>
<td width="50%"><img src="docs/img/fig-compile-3d.png" alt="Parts placed on the host"><br><sub>Parts placed on Llama-3.2-1B</sub></td>
<td width="50%"><img src="docs/img/fig-leaderboard.png" alt="Leaderboard against controls"><br><sub>Every build ranked against the controls</sub></td>
</tr></table>

The pruned checkpoint serves on vLLM. Cross-family grafts use the [parallel branch runtime](wsp/pgraft.py).

## Architecture

```mermaid
flowchart LR
    HF["Open models<br/>76 profiled"] --> MINE["Mine<br/>on Modal"]
    MINE --> LIB[("Parts library<br/>1,369 parts")]
    LIB --> BUILD["Swarm or<br/>canvas"]
    REQ["Request"] --> SPEC["Spec"]
    SPEC --> BUILD
    BUILD --> COMP["Compile + heal<br/>on Modal"]
    COMP --> EVAL["Evaluate vs<br/>controls"]
    EVAL --> OUT["One model"]
    EVAL -. lessons .-> BUILD
    EXA["Exa"] --> SPEC
    MEM[("past.dev memory")] <--> MINE
    MEM <--> BUILD
```

## Results

### 1. Grafting beats fine-tuning

A frozen slice of a larger model, grafted into a small host, beats LoRA and full fine-tuning on every benchmark in the tables below.

- **Slice grafted:** the donor model and the layers taken from it.
- **Base:** the host model untouched.
- **LoRA / Full FT:** the host fine-tuned on the same data as the graft.
- **Adapter / Scrambled:** the graft's connectors with the donor removed, or with its weights shuffled.
- **Graft:** the host with the donor slice and its connectors.

**Domain grafts** (Llama-3.2-1B host, trained on each domain)

| Domain | Slice grafted | Base | LoRA | Adapter | Graft |
|---|---|---|---|---|---|
| AQuA | Qwen2.5-Math-7B L4-20 | 25.5 | 34.5 | 39.0 | **52.0** |
| HEAD-QA | Apollo2-7B L4-20 | 45.8 | 51.7 | 42.8 | **54.8** |
| MedMCQA | Apollo2-7B L4-20 | 41.4 | 39.7 | 37.8 | **45.1** |
| SciQ | Qwen2.5-7B L4-20 | 85.8 | 87.5 | 88.2 | **89.8** |
| MMLU | Qwen2.5-7B L4-20 | 44.6 | 47.1 | 45.6 | **53.1** |

**One general graft** (Llama-3.2-1B host, trained on English only)

| Benchmark | Slice grafted | Base | LoRA | Graft |
|---|---|---|---|---|
| MMLU | Qwen2.5-14B L7-34 | 44.6 | 48.0 | **59.4** |
| ARC-Challenge | Qwen2.5-14B L7-34 | 52.6 | 60.0 | **82.2** |
| HellaSwag | Qwen2.5-14B L7-34 | 34.6 | 45.0 | **65.0** |
| MMLU math | Qwen2.5-14B L7-34 | 28.0 | 33.6 | **50.8** |
| MMLU Spanish | Qwen2.5-14B L7-34 | 37.8 | 38.0 | **52.8** |
| MMLU Chinese | Qwen2.5-14B L7-34 | 40.0 | 38.0 | **49.8** |
| MMLU Japanese | Qwen2.5-14B L7-34 | 36.4 | 35.8 | **43.2** |
| MMLU Arabic | Qwen2.5-14B L7-34 | 37.8 | 35.4 | **42.8** |
| MMLU Hindi | Qwen2.5-14B L7-34 | 31.6 | 35.8 | **39.0** |

**Against a full fine-tune** (same training pool and step budget, with 600 graft steps used for alignment; mean over 2 to 3 seeds; rows in `results/wi_xfam/table.md`). Here the graft arm also trains a LoRA on the host and runs a longer schedule, which is why the same Qwen2.5-7B slice scores 59.6 here and 53.1 in the domain table.

| Host + slice grafted | Benchmark | Base | Full FT | LoRA | Scrambled | Graft |
|---|---|---|---|---|---|---|
| Llama-3.2-1B + Qwen2.5-7B L4-20 | MMLU | 44.6 | 51.1 | 50.0 | 50.3 | **59.6** |
| Qwen2.5-1.5B + Qwen2.5-14B L14-47 | MMLU | 60.4 | 60.8 | 61.9 | 60.8 | **65.9** |
| Qwen2.5-1.5B + Qwen2.5-Math-7B L4-20 | GSM8K | 73.6 | 70.4 | 73.5 | 73.2 | **84.8** |

- **The graft carries the donor's languages.** Trained only on English, it lifts MMLU Spanish by 15 points, Chinese by 10, Japanese and Hindi by 7, and Arabic by 5. LoRA on the same data gains at most 4 points in any of them.
- **The donor weights matter in this comparison.** Scrambled donor weights score at the fine-tuning level, and a full fine-tune of every host weight trails the graft by 8.42 MMLU points and 14 GSM8K points.
- **Bigger donors give more.** On the 1B host, a 7B slice adds 8 to 10 MMLU points, a 14B slice 15, a 32B slice 18.
- **The cost is compute per token.** Llama-1B with a 7B slice runs 5.2B parameters per token. The planner checks every graft plan against the best plain model at that budget before spending GPU time.

**Adding languages.** Request: "I need a Hindi, French, and Japanese medical assistant that runs on my grandma's laptop, under 7B parameters." Sapien keeps the small Llama-3.2-1B host and grafts in a slice of Qwen2.5-7B (layers 4 to 20), 5.2B parameters in all. Reading comprehension on Belebele (900 test items per language, never trained on):

| Model | Params | Hindi | French | Japanese | English |
|---|---|---|---|---|---|
| Llama-3.2-1B base | 1.2B | 38.1 | 52.2 | 45.8 | 58.7 |
| Best fine-tune (LoRA, full fine-tune, same data) | 1.2B | 49.9 | 70.6 | 58.9 | 77.3 |
| Same graft, donor weights scrambled | 5.2B | 50.0 | 68.8 | 57.4 | 77.4 |
| **+ Qwen2.5-7B slice** | 5.2B | **67.3** | **86.7** | **76.0** | **89.7** |
| Native Qwen2.5-1.5B | 1.5B | 48.9 | 76.0 | 68.6 | 82.4 |
| Native Llama-3.2-3B | 3.2B | 63.0 | 81.6 | 70.4 | 86.2 |
| Native Qwen2.5-3B | 3.1B | 61.7 | 85.3 | 79.7 | 90.4 |
| Qwen2.5-7B donor alone | 7.6B | 69.8 | 89.9 | 84.9 | 92.4 |

The graft adds about 30 points in each language (3 seeds), 15 to 20 points more than any fine-tune of the host on the same data, and comes within 3 points of the 7B donor in Hindi and French. French got no training text at all: the graft was trained on Arabic, Japanese, Chinese, Korean and Hindi, and Spanish, Bengali and Swahili rose the same way. Details: [docs/write_in_language.md](docs/write_in_language.md).

### 2. Mining: from toy skills to domain skills

Agents mined progressively harder skills. They started with toy skills small enough to check exactly: Roman numerals, compass directions, the next month or weekday. Switching off one MLP cluster in layer 25 of LFM2.5-2.6B, for example, cut its Roman-numeral score by 0.372 while its control moved by 0.001.

Every attempt, pass or fail, went to past.dev, so each agent built on what the others had found. From there the agents moved on to domain skills: math, science, medicine, law, code and languages.

The library now holds parts for:

| Skill area | Parts |
|---|---|
| Math (including grade-school arithmetic) | 659 |
| Programming languages (Java, Rust, C#, TypeScript, PHP, Swift, C++, SQL, shell and more) | 17 to 20 each |
| Science and professional subjects (chemistry, physics, biology, medicine, clinical knowledge, law, finance) | 17 to 21 each |
| Natural languages (Chinese, Hindi, Russian, French, Japanese, Arabic, Spanish) | 18 to 20 each |
| Tool calling and instruction following | 19 to 20 each |

Qwen2.5-Math-7B alone gave 63 math parts. Gemma-4-26B-A4B gave expert sets that each write output in one language (Russian, German, Chinese, French, Italian, Japanese, Spanish) in layers 20 to 29. In all, the library has 1,606 entries: 1,369 parts from 35 models, 75 model profiles, and 162 stitch recipes, deletion masks, findings and run recipes.

### 3. Compiling: a part from another model family keeps 90% of its skill inside the host

The host and donor often come from different companies, use different tokenizers, and represent text in different hidden spaces, so a donor slice fed the host's raw states produces noise. The compiler translates between them in three steps.

1. **Align.** A small encoder learns to turn the host's hidden states into the states the donor slice expects. It trains by making the donor's next-token predictions on host states match the donor's own predictions on the same text, with positions paired across the two tokenizers by character offsets. Before alignment, Qwen2.5-7B keeps 1.1% of its next-token accuracy when it runs on Llama's states. After 600 training steps (about 2 minutes on an H100) it keeps 89.6%.
2. **Glue.** A decoder reads what the donor slice changed and writes it back into the host, and a per-token gate decides how much to let through. Both start at zero, so the network starts as the exact host. The gate learns to open on domain text (an update of 0.12 to 0.35 times the hidden state's size) and stay nearly shut on general text (0.02 to 0.04).
3. **Heal.** A short training pass on answer letters teaches the host to use the new branch, with a penalty for drifting from the original host. On law text, which no graft trains on, the grafted model drifts less from the base than LoRA does (KL 0.01 against 0.03 to 0.06).

When donor and host share a tokenizer, the connector is close to lossless: a Qwen donor block inside a Qwen base computes what it computes in its own model, at a cost of 0.008 nats.

### 4. Shrinking: removing experts keeps one skill and drops the rest

Qwen3-30B-A3B has 128 experts in each layer. Each layer keeps its top N experts by code saliency: how strongly the router picks an expert on code text, times how much that expert changes the output. The text used to rank and heal is code instructions, never benchmark items.

| Model | Total params | HumanEval | MBPP | MMLU |
|---|---|---|---|---|
| Full Qwen3-30B-A3B | 30.5B | 91.5 | 84.4 | 77.8 |
| Keep 64 experts by code saliency, no training | 16.0B | 87.8 | 79.0 | 44.9 |
| Keep 32 by code saliency, healed | 8.78B | 73.8 | 61.9 | 25.6 |
| Keep 32 random experts, healed (3 seeds) | 8.78B | 6.1 to 11.6 | 7.4 to 23.3 | 24 |

<img src="docs/img/shrink-flow.svg" alt="Expert removal on Qwen3-30B-A3B: rank experts by code saliency, keep the top 64 per layer, serve at half the memory" width="100%">

Half the experts keep HumanEval within 4 points with no training, while MMLU falls 33 points: the other skills leave with the deleted experts. Random experts of the same count lose code entirely, so the choice of experts carries the skill.

On one H200 running vLLM 0.32, the 64-expert model solved 145 of 164 HumanEval items. The full model solved 148. The [original](results/serve_full_30b.json) and [pruned](results/serve_slim_64.json) runs show 47.5% less weight storage on disk and 21.5% higher aggregate decode throughput at batch 32. [Peak GPU allocation](README.md#serving-the-64-expert-checkpoint) remained near 126 GiB in both runs.

| Model | Weights on disk | [vLLM weight memory](results/README.md#demo-1-code-assistant-at-half-the-memory-2026-11-15-one-run-each-greedy) | HumanEval (164) | Decode tok/s, batch 1 / 32 |
|---|---|---|---|---|
| Full Qwen3-30B-A3B | 56.87 GiB | 56.93 GiB | 90.2 | 259 / 2486 |
| Keep 64 experts | 29.86 GiB | 29.92 GiB | 88.4 | 259 / 3021 |

The same ranking keeps whichever skill the request names. For a clinic ("a private assistant that answers medical questions as well as Qwen3-30B, on a smaller GPU we can keep on site") the experts are ranked on medical text. For a law firm they are ranked on legal text. No training in either case, one run each ([demo/README.md](demo/README.md)):

| Request | Model | Total params | Skill score | MMLU general |
|---|---|---|---|---|
| Clinic | Full Qwen3-30B-A3B | 30.5B | MedMCQA 68.0, MMLU medical 86.9 | 77.2 |
| Clinic | Keep 64 experts by medical saliency | 16.0B | MedMCQA 65.9, MMLU medical 84.3 | 65.0 |
| Clinic | Keep 48 by medical saliency | 12.4B | MedMCQA 64.5, MMLU medical 81.3 | 56.8 |
| Clinic | Keep 48 random experts | 12.4B | MedMCQA 31.1, MMLU medical 21.7 | 23.8 |
| Law firm | Full Qwen3-30B-A3B | 30.5B | MMLU law 62.7 | 80.3 |
| Law firm | Keep 64 experts by legal saliency | 16.0B | MMLU law 61.8 | 60.3 |
| Law firm | Keep 48 random experts | 12.4B | MMLU law 24.4 | 24.4 |

At half the size the clinic model loses 2.1 points on MedMCQA and 2.5 on MMLU medical, and the law model loses 0.9 on MMLU law, while general MMLU falls 12 and 20 points. One model gives a code model, a medical model, or a law model depending on which experts the request keeps, and the random control at the same size falls to chance each time.

The result is a standard checkpoint, so quantization and speculative decoding apply to it as to any model; those numbers are in [docs/efficiency.md](docs/efficiency.md) and are not part of Sapien's method.

Verified self-training lifts the 32-expert model. One round samples 10,594 train problems with tests (MBPP train, validation and prompt splits, LeetCodeDataset, APPS and AceCode-87K, with any problem that shares a 13-gram with a HumanEval or MBPP test item dropped), keeps the answers that pass their tests, adds passing answers from the full 30B model, and trains on them. Under vLLM it moves the healed 8.78B model from 82.9 to 83.5 on HumanEval and from 73.2 to 77.0 on MBPP, against 90.9 and 83.7 for the full model in the same harness (one seed; the HumanEval change is inside the noise) ([docs/rft.md](docs/rft.md)).

The same method works at 235B. On Qwen3-235B-A22B-Instruct-2507 (8 H200s, no training), keeping 64 of 128 experts cuts the model from 235.1B to 121.5B parameters and scores 92.7 HumanEval and 87.2 MBPP, against 93.3 and 87.5 for the full model ([docs/moonshot.md](docs/moonshot.md)).

## How we built it

### Mining

For each donor model, a mining agent (GPT-5 in a tool loop) reads the raw weights in a read-only Modal sandbox with no network access. It proposes skill labels (Roman numerals, month successor, per-language output experts) and writes frozen tests for each one, with a matched control text and a chance check. It then switches off candidate parts on a Modal GPU and scores every skill in one teacher-forced pass. A part is switched off in one of four ways: zeroing its MLP columns, zeroing one attention head's output, blocking an expert in the router, or skipping a whole layer.

A part is kept only if:

- its skill drops at least 15% on both the search half and a held-out half the agent sees only as pass or fail;
- every other skill drops by at most max(5%, target drop / 3);
- its matched control moves by no more than that same limit;
- the drop beats each of 5 random parts of the same size and kind in the same layer.

A separate sweep, with no LLM involved, ranks every unit of every layer and builds a skill map of each model. The Qwen3-30B-A3B map covers 48 layers and 38 skills, with a median split-half correlation of 0.98.

The 1,369 parts that passed are 584 expert sets, 430 MLP clusters, 264 blocks and 91 head groups from 35 models (Qwen, Llama, Gemma, LFM, Phi, Granite and domain fine-tunes).

### Compiler

Before building anything, the compiler works out how each source model relates to the base: identical, a fine-tune of the same base, the same tokenizer, or a different family. It decides from small reads of each model's config, tokenizer and a few weight slices, with no full download. The relation sets which build methods are allowed, and the planner takes the first one that fits the size limits.

A part from another model joins the base as a side branch at a chosen layer. It keeps its own attention cache, so generation with a cache gives the same output as without. The same compiler removes experts, layers, neurons or heads for a shrink and runs the distillation heal, and `sapien check` estimates the finished size against the limits before any GPU starts.

### Swarm and studio

The swarm works like an RL environment: planner agents propose programs over the library, a judge ranks them each round, and an analyst keeps a map of what works. Every evaluation costs the same fixed budget, and the baselines (evolutionary search, LoRA, full fine-tune) get the same budget. Each proposal is checked against a schema before it costs an eval.

The studio is a FastAPI app over the compiler and swarm. On the Modal backend each call compiles one program, trains its stitch and heal, scores it, and returns per-component verdicts in one GPU container.

## Sponsor challenges

### <img src="docs/img/logos/exa.png" alt="" height="24"> Exa: research agents that search

Exa runs in two loops.

**Benchmark research.** When someone describes the model they want, a research agent searches the web with Exa, picks 3 to 6 benchmarks that fit the request, and pulls published scores for models of that size. A checker opens each cited page and keeps a score only if the number is really there for that benchmark and model. The spec page shows every search, source and quote.

<img src="docs/img/exa-flow.svg" alt="Exa picks different benchmarks for every request, and a checker keeps only scores found on the source page" width="100%">

**Does it work?** We checked every sourced score by hand across 8 requests. Before the checker, 29 of 59 were right; after it, 24 of 24. Exa also found domain benchmarks a model would not name from memory, such as tau-bench telecom and CaseHOLD.

**Literature priors.** Before proposing a build, the swarm's planners read Exa results on related research. Every search is cached in the repo, so a graded run replays the same results with no network calls. Exa never sees held-out data and does not count against the evaluation budget.

### <img src="docs/img/logos/pastdev.png" alt="" height="24"> past.dev: memory for every agent

past.dev is the project's shared memory. Every agent recalls what the team knows before a task and records what it found after each step.

<img src="docs/img/pastdev-flow.svg" alt="Mining and grafting agents record every attempt to past.dev and recall it before the next one; mining moves from toy skills to domain skills, and grafting learns which donor layers work" width="100%">

- **Mining.** Agents record every part they try, pass or fail, with its score against random parts. Before mining a new model, an agent recalls what the others found, so a Gemma miner starts from what worked in Qwen. (`person_a/mine/shared_memory.py`, audience `wsp-mining`)
- **Compiling.** Each graft records its donor, its layers, where it sits in the host, and its score against the controls. The next round recalls those results to choose which layers and parts to try: the grafts moved to middle donor layers, dense host reads and bigger donors this way.
- **Agent swarm.** The swarm's planners, judge and analyst share lessons within a run, such as "this deletion dropped instruction following from 0.61 to 0.02", so each new design builds on the ones before it. (`wsp/swarm/memory.py`)
- **Fair benchmarks.** A benchmark run reads only its own memory. It gets its own audiences, checks at start that no team notes are visible, and deletes its records at the end.

### <img src="docs/img/logos/modal.png" alt="" height="24"> Modal: training, inference and large-scale experiments

Every GPU step runs on Modal: mining, compiling, healing, scoring and serving.

<img src="docs/img/modal-flow.svg" alt="Modal runs mining on a GPU sized to each model, compiling rounds of 72 parallel cells, one container per build for heal and score, and vLLM benchmarking on H200s" width="100%">

- **Mining engine** (`person_a/mine/engine_app.py`). Deployed classes `EngineL4` through `EngineB200x8`, one per GPU tier, share one `EngineBase`. The client picks the tier from model size. Weights live on a shared volume at a pinned snapshot, and the agent's weight-reading sandbox has no network access.
- **Parallel mining**. Twelve GPT-5 mining agents ran at once across three Modal workspaces on the first night, alongside skill-map jobs for Qwen2.5-32B, Qwen3-30B-A3B and Qwen3.5-35B-A3B, until all three workspaces hit the 10-container GPU limit and mining paused for the compiler's rounds.
- **Compiler rounds** (`modal_round*.py`, 28 rounds). Each round sweeps cells with seeds and controls in parallel containers. Run 2 alone was 72 cells.
- **Studio backend** (`studio/modal_studio.py`). The `wsp-studio` app compiles, heals and scores one program per call on L40S, or H100 when a donor is above about 10B parameters.
- **Serving** (`modal_serve.py`). vLLM 0.32 on H200 measures weight memory, decode and prefill throughput and time to first token for each slimmed model, and the 235B run used 8 H200s.

### <img src="docs/img/logos/openai.png" alt="" height="24"> OpenAI: the model behind every agent

- **Weight-space programming.** The composer writes a model as a Sapien program. It reads the atlas of models and the parts library, writes a program, compiles it on Modal, reads the probe report and revises, then submits one program for scoring. (`composer/agent.py`, [docs/composer.md](docs/composer.md))
- **Mining.** The mining agent reads a donor's raw weights in the sandbox, proposes what each part does, writes tests for its own labels and screens parts by switching them off. `gpt-5.4-mini` writes its end-of-run lesson. (`person_a/mine/agent.py`)
- **Studio.** `gpt-5.4-mini` drafts the spec from a plain-language request and runs the benchmark research with Exa. (`studio/server/`)

## Track 5: Open Track

Sapien is entered in the Open Track. Our question is model construction: can parts borrowed from a bigger model beat fine-tuning a small one?

**The record.** For a fixed host and fixed training data, the strongest standard method is full fine-tuning. In a matched comparison on Llama-3.2-1B (same training pool and step budget, with 600 graft steps used for alignment, 2 to 3 seeds), full fine-tuning reaches 51.1 on MMLU held-out and a Qwen2.5-7B graft reaches 59.6, a difference of 8.42 points computed from the raw runs. The same graft with scrambled donor weights scores 50.3, so the gain comes from the donor's knowledge. The best single configuration, a Qwen2.5-14B slice, averages 59.8 over three runs, picked on MMLU dev and confirmed on held-out.

**The loop.** Mining runs without a human: an agent picks a skill and a layer, writes a frozen test, runs the ablation on Modal, reads the gate against random controls, records the result to past.dev, and picks the next guess. The graft search ran in rounds, each planned from the last round's logs. The swarm automates that step (propose, compile, score at a fixed eval budget, rank, record lessons).

Each decision is logged: `experiments.jsonl` for swarm steps, `results/README.md` for every run with its controls and reading, `library/index.jsonl` with `added_by`, `source` and evidence on every entry, and the past.dev audiences for the reasoning between steps.

## Challenges we ran into

- **Mining takes time.** Users will ask for models in many domains: legal, literature, biology, medicine. Each domain needs its donor models mined and its parts tested before anything can be compiled from them. The skill map of Qwen3-30B-A3B alone took 1,352 GPU-seconds, every candidate part then needs an ablation pass plus five random-part controls, and our mining agents ran with 3-hour caps. Even with twelve agents running in parallel, 35 models have parts in the library. Mining has to run ahead of demand, so the parts already exist when a request arrives.
- **Models are built differently.** A donor and a host rarely match. Llama-3.2-1B has 16 layers and a 2,048-wide hidden state; Qwen2.5-7B has 28 layers and a 3,584-wide one. They split text into different tokens, use different numbers of attention heads, scale their hidden states differently, and park attention on the first token in different ways. Some models route tokens to MoE experts and some (Liquid's LFM) mix in convolution or linear-attention layers. A donor slice fed the host's raw states keeps 1.1% of its own accuracy. The compiler bridges this with a learned encoder and decoder between the two hidden sizes, positions matched across tokenizers by character offsets, the donor's own first-token state fed at position 0, and inputs rescaled to the size the donor expects. That brings the donor back to 89.6%.
- **Choosing benchmarks.** At first we picked benchmarks by hand, and the right ones for a request were hard to find: domains do not map neatly to benchmarks. A telecom support model needs tau-bench's telecom split; a legal helper needs LegalBench and CaseHOLD. Exa turned out to be good at scanning the web for the benchmarks that fit a request and the published scores to compare against. The first version still pulled the wrong number from a results table half the time (29 of 59 checked scores fully right), so we added a checker that opens every cited page and keeps a score only when it appears there for that benchmark and that model: 24 of 24 after the fix.
- **Domains with no right answer.** Sapien's mining gate and its evaluations both need an answer that can be checked: a multiple-choice letter, a unit test, a final number. Creative writing has none. The closest signals are likelihood on held-out text or a judge model's opinion, and neither shows that the writing got better. A request like "a model that is great at creative writing" is the hardest one Sapien gets, and we do not yet have a score for it we would stand behind.

## What's next

- **Mine more parts.** Keep mining open models and grow the library, so more requests can be built from parts that already exist.
- **Test for superadditive composition.** Measure whether combining certain parts gives more than the sum of their separate gains (a non-additive interaction), or less. Two specialists in one 1B host already reach 55.4 MMLU held-out against 53.9 for one; we want the interaction measured across many pairs of experts and blocks, with each part's solo gain as the baseline.
- **Measure cost against fine-tuning.** Grafting trains about 14M connector parameters while the donor stays frozen. We will measure GPU time and dollars per point gained against LoRA and full fine-tuning on the same tasks, to test whether building from parts is a faster, more modular way to make fine-tuned models, and whether it can feed into frontier-scale training.
- **Test the shrunk models more.** Run the 64-expert Qwen3-30B-A3B and the 235B cuts on more code benchmarks and seeds, heal them for the planned 30 minutes, and tune vLLM's MoE kernels for 64 experts, since the cut 30B model prefills 38% slower than the full one under the default settings.

## Team

- **Trisanth** built the compiler and set the research direction.
- **Hanav** built the parts-mining pipeline.
- **Arjun** built and improved the swarm environment.
- **Rex** built the evals and the Exa and past.dev integrations, and ran mining on Qwen, Gemma and Phi models.

## Repository layout

| Folder | What it holds |
|---|---|
| `wsp/` | The Sapien language, compiler, planner (`auto.py`), expert removal (`slim.py`) and the `sapien` CLI |
| `wsp/swarm/` | The agent swarm: planners, judge, budget, baselines, Exa priors, past.dev memory |
| `wsp_eval/` | Evaluation harness and extraction tools |
| `person_a/mine/` | The mining pipeline: Modal engine tiers, ablation hooks, the gate, the mining agents |
| `library/`, `atlas/`, `parts_extracted/` | The parts library, per-model skill maps and extracted part tensors |
| `studio/` | The Sapien studio web app (FastAPI server and browser front end) |
| `composer/` | The agent that writes a Sapien program from a request |
| `modal_*.py` | Every Modal entry point: the pipeline (`modal_sapien.py`, `modal_serve.py`, `modal_swarm.py`) and each experiment round |
| `results/` | The results log and raw rows for every run |
| `docs/` | Design docs, research notes and the full reference |
| `demo/`, `requests/`, `sapien_requests/` | Example requests and the demo plans |
| `scripts/`, `tests/` | Utilities and the CPU test suite |

## Run it

The full language and compiler reference (every graft option, the mask format, Modal profiles) is in [docs/wsp-reference.md](docs/wsp-reference.md).

CPU tests (toy tensors, no model downloads):

```bash
uv venv --python 3.12 && uv pip install -e ".[dev]" && .venv/bin/pytest -q
```

Plan a request with no GPU and no weights, then build it:

```bash
sapien plan demo/requests/code_half_memory.json
modal run modal_sapien.py --request demo/requests/code_half_memory.json
```

Write and compile a program directly:

```bash
sapien check prog.sap
sapien compile prog.sap -o out
sapien compile prog.sap -o ctl --control random
sapien score out --skills humaneval,mbpp,mmlu
```

Studio (stub backend, or `WSP_STUDIO_BACKEND=modal` after `modal deploy studio/modal_studio.py`):

```bash
pip install -e ".[dev,swarm,studio]" && uvicorn studio.server.app:app --port 8765
```

`EXA_API_KEY`, `PAST_API_KEY`, `OPENAI_API_KEY` or `ANTHROPIC_API_KEY`, and Modal tokens are read from `.env`.

## Built with

Python, PyTorch, Hugging Face Transformers 5, safetensors, vLLM, Modal, Exa (`exa-py`), past.dev, FastAPI, GPT-5, LoRA, Deletion Tuning masks, and open-weight models from Qwen, Meta Llama, Google Gemma, Liquid AI, Microsoft Phi and IBM Granite.

## License

Deletion Tuning mask code is from agentic-learning-ai-lab/deleting-weights (MIT). Each mined part keeps the license of its source model, recorded in its library profile.
