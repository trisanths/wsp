![Sapien — model grafting across families](docs/img/cover.svg)

If a larger model already knows how to do something, how much of it do you need to keep?

We built a compiler that takes a request, picks a set of layers or experts, and works out how to connect them to a host model. I built the compiler at the SF AI Research Hackathon. [Hanav, Arjun and Rex](PROJECT.md#team) built the mining, orchestration and evaluation tools.

[Compiler](wsp/compiler.py) · [Example request](demo/requests/xfam_knowledge.json) · [Results by seed](results/wi_xfam/table.md) · [Full project writeup](PROJECT.md)

## Putting part of Qwen inside Llama

We kept Llama 3.2 1B as the host and ran a frozen slice of Qwen 2.5 7B alongside it. The models use different tokenizers. The branch takes Llama’s hidden states, maps them into Qwen’s space, runs the donor layers and maps the result back. Llama still reads the prompt and produces the answer.

I wanted to know whether the extra weights were doing anything useful. We repeated the experiment with the donor weights scrambled, and again with the donor skipped entirely.

| Llama 3.2 1B experiment | Held-out MMLU | Parameters per token |
|---|---:|---:|
| Skip the donor, keep the connectors | 50.33% | 1.25B |
| Scramble the donor weights | 50.27% | 5.21B |
| Fine-tune all of Llama | 51.15% | 1.24B |
| Use the original Qwen layers | **59.57%** | 5.21B |

The graft gained **8.42 percentage points** over full fine-tuning across three seeds on 2,000 held-out questions. When we turned off the branch at evaluation time, the same checkpoints fell to **45.02%**. The graft still needs those layers to answer.

That matters for deployment. The graft ran at 26.54–36.16 tokens/s in these runs. The full fine-tunes ran at 88.55–116.53 tokens/s. We used 600 alignment steps and 4,000 task steps for the graft. The full fine-tune used all 4,600 steps for the task. [Training recipe and costs](docs/write_in_xfam.md)

### Check the comparison

Python 3 is enough to read the [twelve saved runs](results/wi_xfam/rows/). This prints every seed, the paired differences and the scores with the branch off.

```sh
python3 scripts/compare_graft.py
```

## Ask the compiler for a plan

[This request](demo/requests/xfam_knowledge.json) gives the compiler a 5.5B parameter budget. The [saved plan](demo/plans/xfam_knowledge.txt) shows which branch fits, what it costs and why the planner flags a smaller standalone model as a stronger alternative.

From the repo root with Python 3.12 and uv, you can generate the plan locally without model weights or a GPU.

```sh
uv venv --python 3.12
uv pip install -e .
.venv/bin/sapien plan demo/requests/xfam_knowledge.json
```

For a program written in the [Sapien language](docs/language.md), `sapien check program.sap` validates the program and estimates its size. A plan is a proposal. Compiling and evaluating it is a separate step that can require paid compute.

## Not proven

We haven’t shown that the graft beats the best model you could run at the same size or latency. The planner reports 66.6% for a tuned Qwen 2.5 3B. Its underlying runs aren’t in this checkout, so that number is separate from the table above. The comparison here asks what happens when you keep Llama as the host.

## More experiments

- [Cutting Qwen3-235B down to 121.5B parameters](docs/moonshot.md) — what happened to coding scores and what we lost on other tasks.
- [Finding useful parts](docs/partcheck.md) — how we compare candidate components with controls.
- [Building a model from a request](docs/write_in_compiler.md) — the steps between the plan and a saved network.

[Team](PROJECT.md#team) · [Repository map](PROJECT.md#repository-layout) · [Tools and credits](PROJECT.md#sponsor-challenges) · [Licenses](PROJECT.md#license)
