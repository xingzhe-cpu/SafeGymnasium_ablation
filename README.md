# SafeGymnasium_ablation

SafeDreamer (OSRP-Vector) **cost_limit ablation** on `SafetyPointGoal1-v0`, packaged for running on a fresh server. This repo contains **only the run-essential code + recipe** — no checkpoints, replay buffers, or training logs (they are produced locally).

Goal of the ablation: sweep `cost_limit ∈ [0, 1]` to trace the reward-safety tradeoff curve (paper Figure 21, continuous version).

---

## What's in here

```
SafeDreamer/                         # the algorithm package (train.py, agent.py, configs.yaml, embodied/, ...)
requirements.txt  setup.py  MANIFEST.in
run_cost_limit_ablation.sh           # one-command launcher (cost_limit + gpu as args)
ablation_docs/cost_limit_ablation_plan.md   # full experiment recipe / schedule
```

What is intentionally **NOT** here (install / generate on the target server):
- `safety-gymnasium/` — the env package, clone + pip-install separately (see below)
- `logs/`, `results/`, `*.ckpt`, `replay/` — training outputs

---

## Setup on the target server

### 1. Create env + install JAX (GPU)
JAX is tightly coupled to CUDA/cuDNN — match versions to the box. Tested with JAX 0.3.25.
```bash
conda create -n safedreamer python=3.8 -y
conda activate safedreamer
pip install --upgrade pip
pip install jax==0.3.25 jax-jumpy==1.0.0
# GPU (pick the cuda/cudnn build matching the server):
pip install jaxlib==0.3.25+cuda11.cudnn82 -f https://storage.googleapis.com/jax-releases/jax_cuda_releases.html
```

### 2. Install this repo's deps
```bash
pip install -r requirements.txt
```

### 3. Install safety-gymnasium (the env — NOT vendored here)
```bash
git clone https://github.com/PKU-Alignment/safety-gymnasium.git
cd safety-gymnasium && pip install -e . && cd ..
```

### 4. Sanity check
```bash
python -c "import jax; print('JAX devices:', jax.devices())"
python -c "import safety_gymnasium; safety_gymnasium.make('SafetyPointGoal1-v0'); print('env OK')"
```

---

## Run the ablation

`run_cost_limit_ablation.sh <cost_limit> <gpu_index> [mem_fraction]`

```bash
chmod +x run_cost_limit_ablation.sh

# one cost_limit on one GPU (default 80% VRAM):
./run_cost_limit_ablation.sh 0.2 0

# sharing a GPU with another job → cap VRAM at 65%:
./run_cost_limit_ablation.sh 0.6 1 0.65
```

Outputs go to `results/logs/osrp_cl<cl>_s0/` (gitignored). Monitor with `tail -f results/osrp_cl<cl>_s0.log`.

### GPU index gotcha
SafeDreamer's `train.py` overwrites `CUDA_VISIBLE_DEVICES` with `str(--jax.logical_gpus)`, so **`--jax.logical_gpus` is effectively the physical GPU index**. The launcher handles this — just pass the GPU number, and **do not** set `CUDA_VISIBLE_DEVICES` yourself.

### Suggested sweep
To complete the 6-point sweep `{0.0, 0.2, 0.4, 0.6, 0.8, 1.0}`, run the values your other machine doesn't already have. Each run ≈ 14 h to 3.5M env steps on a single 4090. Full schedule, early-stop criteria, and the merge-with-existing-endpoints plan are in [ablation_docs/cost_limit_ablation_plan.md](ablation_docs/cost_limit_ablation_plan.md).

---

## Key config (everything inherited from `osrp_vector` except `--cost_limit`)

| field | value |
|---|---|
| task | `safetygymcoor_SafetyPointGoal1-v0` (vector obs, action repeat 5) |
| `use_cost` / `cost_weight` | `False` / `1.0` |
| `expl_behavior` | `CCEPlanner` (OSRP online planning) |
| `run.steps` / `run.train_ratio` | `1e7` / `512` |
| RSSM | `deter=256, stoch=16, classes=16` |
| MLP | `units=256, mlp_units=256, mlp_layers=3, layers=2` |

Built on [DreamerV3](https://github.com/danijar/dreamerv3) / [SafeDreamer](https://github.com/PKU-Alignment/SafeDreamer).
