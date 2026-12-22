![Sapien — model grafting across families](docs/img/cover.svg)

# Building language models from pretrained components

Sapien is a research compiler that can attach layers from one language model to another or remove experts to fit a smaller memory budget. A request specifies the base model, the skills to add or preserve, and limits on parameters and training time. The compiler proposes a build and a set of control experiments.

[Quickstart](#quickstart) · [Architecture](#architecture) · [Grafting](#cross-family-grafting) · [Expert pruning](#expert-pruning) · [Next experiments](#next-experiments) · [Project report](PROJECT.md)

| Use case | Experiment | Main result | Cost |
|---|---|---|---|
| Add general knowledge to a Llama host | [Qwen2.5-7B → Llama-3.2-1B](demo/requests/xfam_knowledge.json) | **59.57%** held-out MMLU vs **51.15%** for full host fine-tuning | 5.21B parameters per token vs 1.24B |
| Fit a coding specialist into a smaller weight budget | [Qwen3-30B-A3B, 64 of 128 experts](demo/requests/code_half_memory.json) | **87.8%** HumanEval vs **91.5%** before pruning | General MMLU fell from 77.8% to 44.9% |
| Test transfer across languages | [Multilingual reading](demo/requests/language.json) | **67.3%** Hindi Belebele vs **49.9%** for the best host fine-tune in the [language study](docs/write_in_language.md) | The donor branch still runs at inference |

## Quickstart

### Inspect the evidence

From the repository root, Python 3 can recalculate the main comparison from [twelve saved runs](results/wi_xfam/rows/) without downloading model weights.

```sh
python3 scripts/compare_graft.py
```

The script prints each seed, the mean, sample standard deviation, parameters per token and decode rates. The last three lines should read

```text
Graft minus fullft: +8.42 points (paired range +7.40 to +9.50)
Graft minus scrambled_l: +9.30 points (paired range +9.00 to +9.75)
Same checkpoints with the branch off at evaluation: 45.02%
```

### Plan a build locally

Install the CLI with Python 3.12 and uv. The example planner works on CPU without the model weights.

```sh
uv venv --python 3.12
uv pip install -e .
.venv/bin/sapien plan demo/requests/xfam_knowledge.json
```

The [input request](demo/requests/xfam_knowledge.json) specifies which model must remain in place and which costs the compiler may incur.

```json
{
  "name": "xfam_knowledge",
  "base": "unsloth/Llama-3.2-1B-Instruct",
  "add": [{"skill": "knowledge", "sources": ["Qwen/Qwen2.5-7B-Instruct"]}],
  "remove": [],
  "keep": [],
  "limits": {"max_total_params_b": 5.5, "max_active_params_b": 5.5, "max_heal_minutes": 150},
  "reported": ["cais/mmlu", "allenai/ai2_arc", "allenai/openbookqa"],
  "seed": 1
}
```

Read the [saved plan](demo/plans/xfam_knowledge.txt) in this order.

1. **Feasibility.** The proposed parallel graft fits the parameter budget. The plan records refusals and warnings separately.
2. **Controls.** Check which baselines will receive the same data and optimizer-step budget. A single compile uses one seed.
3. **Standalone alternative.** The plan flags a smaller Qwen model with a higher recorded score. A feasible graft can still be a poor deployment choice.

For explicit component placement, [write a Sapien program](docs/quickstart.md) and run `sapien check program.sap` to validate it and estimate its size. Compilation loads weights and can require substantial GPU resources. The [compiler walkthrough](docs/write_in_compiler.md) covers the optional paid Modal run, saved network and evaluation outputs.

### Explore the compiler in Studio

The [Studio interface](studio/README.md) lets you inspect a specification and place components on a canvas. The following preview uses scripted agents and simulated evaluations. It runs without a model download or a paid build.

```sh
uv pip install -e ".[dev,swarm,studio]"
WSP_STUDIO_BACKEND=stub WSP_STUDIO_LLM=none \
  .venv/bin/uvicorn studio.server.app:app --host 127.0.0.1 --port 8765
```

Open [Studio locally](http://127.0.0.1:8765/) and try the coding request. The preview illustrates the workflow. The benchmark tables below come from saved hardware runs.

## Architecture

<table>
<tr>
<td width="50%"><img src="docs/img/fig-mine.png" alt="Sapien Studio showing the stages of mining a donor model"><br><sub>Mining candidate components from a donor</sub></td>
<td width="50%"><img src="docs/img/fig-spec.png" alt="Benchmark selection for an incoming request"><br><sub>Choosing benchmarks for the requested skill</sub></td>
</tr>
<tr>
<td width="50%"><img src="docs/img/fig-compile-3d.png" alt="A donor component placed alongside layers of the Llama host"><br><sub>Placing components in Llama-3.2-1B</sub></td>
<td width="50%"><img src="docs/img/fig-leaderboard.png" alt="Evaluation results comparing builds with control runs"><br><sub>Comparing builds with controls</sub></td>
</tr>
</table>

The mining pipeline and the compiler answer different questions. Removing a component measures how much its **original model depends on it**. A transplant experiment measures how much a **different model can use it**. The second claim requires its own controls.

```mermaid
flowchart TD
    D["Donor models"] --> A["Ablate candidate components"]
    A --> L["Parts library"]
    R["Skill request and limits"] --> P["Planner"]
    L --> P
    P --> G["Attach a donor branch"]
    P --> S["Remove low-ranked experts"]
    G --> H["Train connectors and host adapters"]
    S --> E["Evaluate against controls"]
    H --> E
    E -. "Refine placement or budget" .-> P
```

### Finding parts

A mining agent proposes a skill, freezes a set of probes and tests the effect of disabling components. The [hackathon catalog](PROJECT.md#mining) reported **1,369 candidates across 35 models**.

| Component | Intervention | Candidates |
|---|---|---:|
| Expert set | Block the selected experts at the router | 584 |
| MLP cluster | Zero the corresponding columns | 430 |
| Transformer block | Skip the layer | 264 |
| Attention head group | Zero the selected head outputs | 91 |

The original filter required a target drop of at least 15% on both probe halves and a larger effect than each of five random groups of the same kind and size in that layer. The maximum allowed drop on other skills and the matched control was `max(5%, target drop / 3)`.

A [subsequent audit](docs/partcheck.md#inputs) found that 1,355 of 5,354 held-out items repeated search items across 110 skill files. The stricter checker removes overlapping examples before testing whether enough independent items remain. Treat the catalog as a search space. Its size does not count successful transfers.

### Choosing a build

The [planner](wsp/auto.py) checks model compatibility, capacity and budget. The [lineage checks](wsp/lineage.py) distinguish compatible weights from donors that use a different family or tokenizer. Two output formats matter in practice.

- **Parallel graft.** A trained connector routes hidden states through frozen donor layers. Loading the result requires the [graft execution path](wsp/pgraft.py).
- **Pruned checkpoint.** The [expert removal code](wsp/slim.py) reduces the expert count in each layer. The resulting coding specialist ran on vLLM.

## Cross-family grafting

[Llama-3.2-1B and Qwen2.5-7B](docs/write_in_xfam.md) split the same text into different tokens. Their hidden states also have different widths. Sapien pairs positions by character end offsets during alignment. During generation, Llama tokenizes the prompt and produces the output distribution.

```mermaid
flowchart LR
    A["Llama layer 7"] --> B["Encoder<br/>2048 to 3584"]
    B --> C["Frozen Qwen<br/>layers 4–20"]
    C --> D["Decoder and<br/>per-token gate"]
    A --> E["Residual sum"]
    D --> E
    E --> F["Remaining<br/>Llama layers"]
```

The encoder learns to present Llama states to the Qwen layers. The decoder maps the branch output back to Llama's width. A learned gate controls the size of the update at each token. The connectors and a rank-16 LoRA on the host account for **26.49 million trainable parameters**. The frozen branch adds about 3.97 billion parameters to the inference path.

### Measuring the contribution of the donor

Each run used 4,600 optimizer steps. The graft used 600 for alignment and 4,000 for task training. The full fine-tune spent all 4,600 on the task. The comparison matches the training pool and step count. The arms differ in compute and task-token exposure.

![MMLU by seed. The graft scores 58.85–60.40% and every control scores below 52%.](docs/img/graft-seeds.svg)

| Training condition | MMLU, mean ± SD | ARC-Challenge | OpenBookQA | Params/token |
|---|---:|---:|---:|---:|
| Skip the donor, train the connectors | 50.33 ± 0.70% | 68.8% | 77.7% | 1.25B |
| Scramble the donor weights | 50.27 ± 0.40% | 69.2% | 77.8% | 5.21B |
| Fine-tune the full host | 51.15 ± 0.28% | 69.5% | 78.5% | 1.24B |
| Keep the pretrained donor | **59.57 ± 0.78%** | **85.3%** | **87.1%** | 5.21B |

The table uses seeds 1–3 and 2,000 held-out MMLU questions. [Per-seed scores and additional LoRA controls](results/wi_xfam/table.md) include the wider donor span and development runs.

Two tests isolate what the branch contributes. Scrambling its weights before training costs **9.30 points** at the same size. Disabling the branch after training reduces the original checkpoints to **45.02%**. The host still relies on the donor to answer.

**Inference cost.** At batch one the graft decoded at 26.54–36.16 tokens/s versus 88.55–116.53 for full host fine-tuning. This is an accuracy gain for a fixed host. If the base model can change, compare against a standalone model first.

### Does the transfer extend to other languages?

The [language experiment](docs/write_in_language.md) trained a separate graft with the same host and donor span. It evaluated reading comprehension on 900 Belebele items per language. French and Swahili were absent from the adaptation data. The source models may have encountered both during pretraining.

| Configuration | Hindi | Japanese | French | Swahili |
|---|---:|---:|---:|---:|
| Original Llama host | 38.1% | 45.8% | 52.2% | 36.0% |
| Full host fine-tune | 48.6% | 58.0% | 67.2% | 45.0% |
| Scrambled donor | 50.0% | 57.4% | 68.8% | 45.2% |
| Pretrained donor branch | **67.3%** | 76.0% | **86.7%** | **61.2%** |
| Standalone Qwen2.5-3B | 61.7% | **79.7%** | 85.3% | 42.4% |

The graft exceeded the full host fine-tune in all four languages. Standalone Qwen2.5-3B was stronger in Japanese at a lower parameter cost per token. The [saved runs](results/wi_lang/rows/) cover three seeds for the full fine-tune and graft, two for the scrambled donor and one for each standalone reference.

### Not proven

The experiments have yet to establish an advantage over the strongest standalone model at equal latency or memory. The planner [reports 66.6%](demo/plans/xfam_knowledge.txt) for a tuned Qwen2.5-3B at 3.09B parameters per token. The underlying reference runs are absent from this checkout, so that figure stays outside the three-seed table.

## Expert pruning

The [coding request](demo/requests/code_half_memory.json) puts a 16.1B ceiling on total parameters while preserving code generation. For each layer, Sapien ranks experts by how often and how strongly the router uses them on code, weighted by their contribution to the output. It retains the highest-ranked experts in that layer. A short recovery training pass is optional.

![Expert selection and removal in Qwen3-30B-A3B](docs/img/shrink-flow.svg)

| Qwen3-30B-A3B configuration | Total params | HumanEval | MBPP | MMLU |
|---|---:|---:|---:|---:|
| Original, 128 experts per layer | 30.5B | 91.5% | 84.4% | 77.8% |
| Top 64, no recovery training | 16.0B | 87.8% | 79.0% | 44.9% |
| Top 32, recovery training | 8.78B | 73.8% | 61.9% | 25.6% |
| Random 32, recovery training, three seeds | 8.78B | 6.1–11.6% | 7.4–23.3% | 24% |

At 64 experts, HumanEval fell 3.7 points while MMLU fell 32.9. At 32 experts, the random controls show how much the selection rule matters. [Experiment records](results/round19_rows.json) · [Other domain requests](demo/results_tables.md)

### Serving the 64-expert checkpoint

A separate vLLM 0.32.0 run on one NVIDIA H200 measured 64 prompts and 256 generated tokens per request. The HumanEval counts below belong to that serving run. The table above comes from the pruning study.

| Measurement | [Original run](results/serve_full_30b.json) | [64-expert run](results/serve_slim_64.json) |
|---|---:|---:|
| Weight files on disk | 56.87 GiB | 29.86 GiB |
| [Loaded weights in vLLM](results/README.md#demo-1-code-assistant-at-half-the-memory-2026-11-15-one-run-each-greedy) | 56.93 GiB | 29.92 GiB |
| Peak GPU allocation | 126.49 GiB | 126.37 GiB |
| Prefill, tokens/s | 7,771 | 4,798 |
| Median time to first token | 59.30 ms | 59.09 ms |
| Decode, batch 1, tokens/s | 259.35 | 258.92 |
| Decode, batch 32, aggregate tokens/s | 2,486 | 3,021 |
| HumanEval solved | 148/164 | 145/164 |

The weight files were **47.5% smaller**. The [serving harness](modal_serve.py) lets vLLM reserve space for a KV cache, which explains why peak memory use stayed near 126 GiB. Batch-32 decode throughput rose **21.5%**, single-request decode was essentially flat and prefill throughput fell **38.3%**. The two expert counts used different kernel configurations. Each configuration ran once.

For a deployment decision, compare the [dense Qwen2.5-Coder-7B run](results/serve_coder_7b.json) as well. It solved 140 of 164 tasks with 14.19 GiB of weights on disk. The 64-expert model solved five additional tasks at roughly twice the weight size. [Side-by-side generations](results/demo_code_outputs.md) show where the specialist also lost fluency. The [serving sweep](docs/efficiency.md) compares quantization and smaller GPUs.

## Next experiments

| Research question | Proposed test | Decision criterion |
|---|---|---|
| Can the compiler find a useful part automatically? | Select candidates on disjoint probes, then compare transfers with random parts and an intact host on unseen examples. | Reproduce the gain across seeds after overlap removal. |
| Can a graft justify its serving cost? | Sweep donor span and insertion layer against standalone models under the same memory and latency limits. | Retain only configurations that improve held-out accuracy at the matched budget. |
| Can pruning protect secondary skills? | Rank experts with a mixture of code and general text. Repeat the [235B experiment](docs/moonshot.md) with both tasks scored. | Report the full code versus general-knowledge tradeoff and measure actual peak memory. |

## Repository guide

| Area | Entry points |
|---|---|
| Requests and language | [Examples](demo/requests/) · [Saved plans](demo/plans/) · [Language guide](docs/language.md) · [Reference](docs/wsp-reference.md) |
| Discovery | [Mining](person_a/mine/) · [Library](library/) · [Skill maps](atlas/) · [Transfer checks](wsp/partcheck.py) |
| Compilation | [Compiler](wsp/compiler.py) · [Graft stage](wsp/pgraft_stage.py) · [Model construction](docs/write_in_compiler.md) |
| Agents and interface | [Swarm](wsp/swarm/) · [Composer](composer/) · [Studio](studio/) |
| Verification | [Evaluation harness](wsp_eval/) · [Saved results](results/) · [Tests](tests/) · [Benchmark script](scripts/compare_graft.py) |

## Contributors and attribution

Built at the SF AI Research Hackathon in San Francisco. **Trisanth** led the research and built the compiler, **Hanav** built the mining pipeline, **Arjun** developed the swarm environment, and **Rex** built the evaluations and Exa and past.dev integrations and ran mining on Qwen, Gemma and Phi.

The [project report](PROJECT.md) covers the original experiments and [infrastructure](PROJECT.md#sponsor-challenges). Deletion Tuning mask code comes from agentic-learning-ai-lab/deleting-weights under MIT. Each mined part retains its source model's license, recorded in its library profile.
