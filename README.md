# flybench

flybench benchmarks AI agents on production kernel work for AMD Instinct MI355X (gfx950): for the operators
frontier open models run in serving, agents write FlyDSL that must beat production's own kernel on each real shape,
so a win is a kernel production can ship.

![From serving recipes to a production kernel](docs/figures/overview.svg)

## What makes it different

- **Real serving shapes.** Each task holds every shape production serves for one operator and format, across
  models, engines and TP splits, with some shapes held out.
- **Production's kernel is the bar.** We replay each deployment's dispatch and time the kernel it picks on every
  shape, or the FlyDSL starting code where that is already faster.
- **FlyDSL in the upstream source.** The agent edits the code production builds from, so a win is ready to merge.

![KernelBench and SOL-ExecBench problems next to a flybench task](docs/figures/why.svg)

New open models arrive every few weeks, and how fast their kernels reach production quality decides how well they
run on AMD GPUs. flybench measures agents on exactly that work, and gives agent builders real production kernels to
iterate their workflows on.

## What a task looks like

One operator in one data format at one serving phase. Each dot is a timed shape, colored by what sets its bar:

![Four flybench tasks](docs/figures/tasks.svg)

All tasks: [task catalog](docs/CATALOG.md).

## Run an agent

![The agent workspace and its task brief](docs/figures/agent_view.svg)

```bash
docker pull ghcr.io/arist12/flybench-release:0.0.1
# start the container with the GPU flags in docker/README.md, then inside it:
flybench workspace moe-stage1.a8w4.decode --dir /job
# run any agent in /job; it iterates with /job/evaluate, then:
/job/evaluate --diff > my.patch
flybench evaluate moe-stage1.a8w4.decode --patch my.patch --out results/
```

A patch wins when it is correct on every checked call and beats the bar by at least 2% on the shapes it claims,
held-out ones included, with none of them slower. Scoring with the held-out set:
[docker/README.md](docker/README.md#official-scoring-the-held-out-pool).

## Add a model or kernel

Ask your coding agent, with the bundled [`flybench-add-task`](skills/flybench-add-task/SKILL.md) skill:

```text
Use skills/flybench-add-task to add <model> served by <engine> to flybench.
```

It collects the real shapes, finds production's kernel for each, sets up the starting code and fp64 reference, and
validates the task.

## Who sets the bar

![Who sets the bar, per operator family](docs/figures/bar_sources.svg)

Where FlyDSL code already beats production, it sets the bar instead; on 53 shapes it is faster by 2% or more
([list](docs/OPPORTUNITIES.md)). A task ships only if production timed against itself stays within 2%, the starting
code is correct on every shape, and every cheat probe is refused ([validation](docs/VALIDATION.md)).

## Reference

[Benchmark card](BENCHMARK_CARD.md) · [Rules](docs/RULES.md) · [Agent contract](docs/AGENT_CONTRACT.md) ·
[Task catalog](docs/CATALOG.md) · [Validation](docs/VALIDATION.md) · [Images](docker/README.md) ·
[Maintaining flybench](AGENTS.md)

Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)) · cite as flybench 0.0.1 ([BibTeX](BENCHMARK_CARD.md#citation))
