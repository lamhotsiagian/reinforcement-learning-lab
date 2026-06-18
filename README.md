# rl_interview_lab

The runnable code companion to **_The AI Engineer's Reinforcement Learning
Interview Guide_**. One small, dependency-light package implements every
algorithm discussed in the book, on a single environment family, so you can read
a chapter and then run exactly the code it describes.

Everything runs on a laptop **CPU** in seconds to minutes. No GPU required.

## Install

```bash
python -m venv .venv && source .venv/bin/activate   # optional but recommended
pip install -r requirements.txt
```

> PyTorch 2.2.x is built against the NumPy 1.x ABI, so `requirements.txt` pins
> `numpy<2`. If you already have NumPy 2 installed, run the requirements file in
> a fresh environment.

## Run the whole thing

```bash
PYTHONPATH=. python scripts/demo.py            # every chapter, short runs
PYTHONPATH=. python scripts/demo.py classical  # tabular chapters only
PYTHONPATH=. python scripts/demo.py deep       # deep-RL chapters only
```

Each module is also runnable on its own:

```bash
PYTHONPATH=. python -m rl_interview_lab.classical.dynamic_programming
PYTHONPATH=. python -m rl_interview_lab.deep.ppo
```

## Chapter-to-module map

| Chapter | Module | What it implements |
|--------:|--------|--------------------|
| 01 | `envs/gridworld.py` | The tabular MDP reused by all classical chapters |
| 02 | `classical/dynamic_programming.py` | Policy iteration, value iteration |
| 03 | `classical/monte_carlo.py` | First-visit MC prediction & control |
| 04 | `classical/td_control.py` | Q-learning (off-policy), SARSA (on-policy) |
| 05 | `deep/dqn.py` | DQN: replay buffer, target net, Double-DQN |
| 06 | `deep/reinforce.py` | Monte-Carlo policy gradient |
| 07 | `deep/a2c.py` | Advantage actor-critic |
| 08 | `deep/ppo.py` | PPO: clipped surrogate + GAE |
| 09 | `games/selfplay.py` | Self-play tabular agent (tic-tac-toe) |
| 10 | `sim2real/domain_randomization.py` | Randomized dynamics + robustness eval |
| 11 | `rlhf/reward_model.py`, `rlhf/dpo.py` | Bradley-Terry reward model, DPO |
| 12 | `marl/independent_q.py` | Independent Q-learners (MARL baseline) |

## Tests, reproducibility, and figures

```bash
pip install -r requirements-dev.txt      # adds pytest + matplotlib
PYTHONPATH=. pytest -q                    # fast smoke + correctness tests

# regenerate the book's learning-curve figures (cached per seed, resumable)
PYTHONPATH=. python scripts/make_plots.py gen-classical data/
PYTHONPATH=. python scripts/make_plots.py gen-dqn       data/
PYTHONPATH=. python scripts/make_plots.py gen-reinforce data/
PYTHONPATH=. python scripts/make_plots.py gen-a2c       data/
PYTHONPATH=. python scripts/make_plots.py gen-ppo       data/
PYTHONPATH=. python scripts/make_plots.py render        data/ ../figures/
```

The tests pin reproducibility (same seed ⇒ identical tabular results) and check
that GridWorld is a valid MDP, that DP/MC/TD agree and learn, and that every
deep-RL component constructs and steps. All figures are reported as a seed-mean
with a ±1 std band, never a single run (Henderson et al., 2018).

### Continuous integration

Minimal GitHub Actions workflow (`.github/workflows/ci.yml`):

```yaml
name: ci
on: [push, pull_request]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with: { python-version: "3.10" }
      - run: pip install -r rl_interview_lab/requirements-dev.txt
      - run: cd rl_interview_lab && PYTHONPATH=. pytest -q
```

## Design notes

* **One environment family.** GridWorld is reused from Chapter 1 through 4 so the
  jump from planning (DP) to learning (MC/TD) is a code diff, not a new problem.
* **Honest results.** Smoke runs are short; numbers show *learning has started*,
  not final benchmark scores. Train longer for convergence.
* **Interview-shaped code.** Each file is written the way you would defend it in
  a senior interview — explicit names, documented trade-offs, no clever golf.

## License

Provided as educational material accompanying the book. © AI Engineering Insider.
# reinforcement-learning-lab
