<p align="center">
  <img src="assets/trpo-banner.png" alt="TRPO: Trust Region Policy Optimization" width="100%" />
</p>

<p align="center">
  <img src="assets/trpo_acrobot.gif" width="420" alt="TRPO Acrobot-v1 demo" />
</p>

<p align="center">
  <em>TRPO swinging up <code>Acrobot-v1</code>: the three fastest of eight sampled episodes from <code>best.pt</code>. Over 100 held-out sampled episodes it averages -109.3, and every episode reaches the goal.</em>
</p>

# Trust Region Policy Optimization (TRPO)

## Overview
TRPO is an on-policy actor-critic method that improves the policy by the largest step that stays inside a trust region defined by a KL-divergence bound. This implementation supports **both continuous (`Box`) and discrete (`Discrete`) action spaces**, uses Generalized Advantage Estimation (GAE) with a separate value baseline, and follows the structure of the other agents in this repo (PPO, SAC, TD3, etc.).

## Highlights
- Trust-region update solved with conjugate gradient + Fisher-vector products and a backtracking line search.
- One policy interface, two heads: tanh-Gaussian for continuous actions, categorical for discrete actions.
- GAE advantages, a separate value network, KL / entropy / line-search diagnostics, and WandB logging.
- Episode boundaries handled as in PPO: same-step autoreset (no reset-only steps in the batch), time limits bootstrapped from the pre-reset final observation, and GAE masks aligned with the transition that ended.
- Vectorized Gym environments, tqdm progress, checkpoint helpers, and deterministic-or-sampled evaluation.

## What is TRPO?
TRPO (Schulman et al., 2015) is a **policy-gradient** method built around one idea: take the biggest improvement step you can while keeping the new policy *close* to the old one, where "close" is measured by KL divergence. Staying inside this **trust region** avoids the destructive, too-large updates that plain policy gradients can take.

- **Actor** $\pi_\theta(a \mid s)$ - the policy. Continuous actions use a tanh-squashed diagonal Gaussian; discrete actions use a softmax categorical.
- **Critic** $V_\phi(s)$ - a value baseline trained by regression, used to form GAE advantages.

Each update maximizes a surrogate objective subject to a hard KL constraint. Because that constrained problem has no closed form for deep nets, TRPO approximates it: a linear model of the objective and a quadratic (Fisher) model of the KL give a natural-gradient step, computed with conjugate gradient, then shrunk by a line search until the real KL and improvement checks pass.

## The Math Behind TRPO

**Constrained objective.** TRPO maximizes the importance-sampled surrogate advantage subject to a trust-region (KL) constraint:

$$
\max_{\theta}\ \ \mathbb{E}_{s,a \sim \pi_{\text{old}}}\left[ \frac{\pi_\theta(a \mid s)}{\pi_{\text{old}}(a \mid s)}\, A^{\pi_{\text{old}}}(s, a) \right]
\quad \text{subject to} \quad
\mathbb{E}_{s \sim \pi_{\text{old}}}\big[ D_{\mathrm{KL}}(\pi_{\text{old}} \,\|\, \pi_\theta) \big] \le \delta .
$$

**Advantages (GAE).** Let $d_t$ mark that transition $t$ ended its episode (a termination or a time limit) and $z_t$ mark a true termination only. The next state $s'_t$ is the pre-reset final observation when a time limit ends the episode. Advantages use Generalized Advantage Estimation with the value baseline $V_\phi$:

$$
\delta_t = r_t + \gamma\,(1 - z_t)\, V_\phi(s'_t) - V_\phi(s_t),
\qquad
\hat A_t = \delta_t + \gamma \lambda\,(1 - d_t)\, \hat A_{t+1} .
$$

A time limit keeps its bootstrap value, but neither a time limit nor a termination lets advantages flow in from the next episode. At the end of a rollout, the last transition bootstraps from the value of its next state.

**Linear-quadratic approximation.** Let $g = \nabla_\theta L(\theta)$ be the surrogate gradient and $F$ the Fisher information matrix (the Hessian of the mean KL at $\theta_{\text{old}}$). TRPO solves for the natural-gradient direction

$$
F x = g
$$

with **conjugate gradient**, never forming $F$ explicitly: it only needs Fisher-vector products $F v = \nabla_\theta\big( (\nabla_\theta \overline{D}_{\mathrm{KL}})^\top v \big)$ (plus a small damping $\;+\,\eta v$).

**Step size and line search.** The largest step along $x$ that respects the KL bound is

$$
\theta_{\text{new}} = \theta_{\text{old}} + \alpha\, \sqrt{\frac{2\delta}{x^\top F x}}\; x ,
$$

and a backtracking line search shrinks $\alpha \in \{1, c, c^2, \dots\}$ until the measured KL is $\le \delta$ **and** the surrogate actually improves; otherwise the update is rejected.

**Value update.** The critic minimizes half the mean squared error to the GAE returns $\hat R_t = \hat A_t + V_\phi(s_t)$:

$$
L_V(\phi) = \frac{1}{2}\,\mathbb{E}_t\big[ (V_\phi(s_t) - \hat R_t)^2 \big] .
$$

**KL per action type.** The constraint uses the closed-form KL of the policy distribution: a **diagonal-Gaussian** KL for continuous actions, and a **categorical** KL $\sum_i p^{\text{old}}_i (\log p^{\text{old}}_i - \log p^{\text{new}}_i)$ for discrete actions.

### Algorithm summary
1. Roll out the current policy for a batch of steps; record actions, log-probs, rewards, values, episode-end flags and true terminations.
2. Evaluate next-state values (final observations for time limits), then compute GAE advantages $\hat A_t$ and returns $\hat R_t$.
3. Compute the surrogate gradient $g$; solve $F x = g$ by conjugate gradient.
4. Take the trust-region step with a backtracking line search on KL + improvement.
5. Fit the value network to $\hat R_t$ for a few gradient steps. Repeat.

### Symbol to code map
| Symbol | Meaning | Where in code |
| --- | --- | --- |
| $\pi_\theta$ | policy (actor) | `GaussianPolicy` / `CategoricalPolicy` in `trpo/networks.py` |
| $V_\phi$ | value baseline | `ValueNetwork`; `agent.value_fn` |
| $L(\theta)$ | surrogate objective | `surrogate()` in `TRPOAgent.update` |
| $\hat A_t$, $\hat R_t$ | GAE advantage / return | `TRPOAgent.compute_gae` |
| $d_t$, $z_t$ | episode end / true termination | `dones_buf`, `terminations_buf` in `main.py` |
| $V_\phi(s'_t)$ | next-state bootstrap value | `next_values_buf`, `_bootstrap_observations` in `main.py` |
| $F x = g$ | natural gradient solve | `_conjugate_gradient`, `fisher_vector_product` |
| $\delta$ | KL trust-region bound | `max_kl` |
| line search | KL + improvement backtrack | `TRPOAgent._line_search` (`line_search_coef`, `line_search_steps`) |
| $D_{\mathrm{KL}}$ | policy KL (Gaussian / categorical) | `policy.kl(...)` |

## Environments
TRPO is trained here on two distinct tasks to exercise both policy heads and to compare continuous vs. discrete control:

- **`Acrobot-v1`** (discrete, 3 actions) - the showcase. A two-link swing-up task that TRPO solves quickly and cleanly.
- **`BipedalWalker-v3`** (continuous, `Box(4)`) - a harder locomotion benchmark used as the continuous comparison.

## Quickstart
```bash
# Discrete showcase (Acrobot)
python -m TRPO.main train --config TRPO/configs/acrobot.yaml
python -m TRPO.main demo  --config TRPO/configs/acrobot.yaml --model_path TRPO/checkpoints_acrobot/best.pt

# Continuous comparison (BipedalWalker)
python -m TRPO.main train --config TRPO/configs/bipedalwalker.yaml
python -m TRPO.main demo  --config TRPO/configs/bipedalwalker.yaml --model_path TRPO/checkpoints_bipedalwalker/best.pt
```
Authenticate with WandB via `--wandb_key YOUR_KEY`, or export `WANDB_API_KEY` in your environment (the CLI flag takes precedence) - matching the PPO / SAC / TD3 / A3C / DDPG convention. Checkpoints and the best-so-far `best.pt` snapshot are written under each config's `checkpoint_dir`.

### Running with uv
```bash
uv venv .venv
uv sync                              # installs deps incl. gymnasium[box2d], matplotlib, imageio
uv run python -m TRPO.main train --config TRPO/configs/acrobot.yaml
```
BipedalWalker needs Box2D. It ships via `gymnasium[box2d]`; if a fresh env lacks it: `uv pip install "gymnasium[box2d]"`.

## Tests
```bash
# from the repo root (conda env rlhero, or any env with the deps installed)
python -m pytest tests/trpo/

# or with uv
uv run python -m pytest tests/trpo/
```
The tests use stubbed environments and cover both the Gaussian and categorical paths (action bounds/dtypes, a trust-region update that respects `max_kl`, GAE at episode boundaries (termination versus time limit), same-step autoreset, time-limit bootstrapping from final observations, and the train/demo loops).

## Configuration
YAML files in `TRPO/configs/` expose the experiment knobs:
- **Environment**: Gym id, render mode, vectorized env count, and optional `env_kwargs`.
- **Training**: total timesteps, rollout horizon, discount/GAE factors, KL bound, conjugate-gradient settings, line-search coefficients, value-fit steps, and entropy bonus.
- **Model**: shared hidden sizes and activation for the policy and value networks.
- **Logging / Inference**: checkpoint cadence, log paths, WandB metadata, eval episode count, and `eval_deterministic`.

## Training results & analysis
Both runs trained offline with seed 0 and the configs in `TRPO/configs/`, then were evaluated on 100 held-out episodes (seeds 380000 to 380099). `best.pt` is the checkpoint with the best average over the last 10 training episodes; no checkpoint was chosen on the evaluation seeds.

| Run | Action space | Steps | Best training average (10 episodes) | Evaluation of `best.pt` (100 episodes) |
| --- | --- | --- | --- | --- |
| Acrobot-v1 | discrete | 393,216 (48 updates) | -96.1 | **-109.3 +/- 38.8 sampled**; reaches the goal in 100 of 100 |
| BipedalWalker-v3 | continuous | 1,998,848 (122 updates) | -48.2 | **-34.9 +/- 1.8 deterministic**; no falls, never finishes the course |

**Acrobot (discrete) is the better result.** The training average climbs from -500 to -110 by step 155,648 and ends at -98.3. Every accepted update kept the KL to the old policy between 0.0032 and 0.0069, inside `max_kl = 0.01`, and the line search accepted the full step in all 48 updates. Gymnasium counts Acrobot as solved at an average of -100; `best.pt` comes close with sampled actions but does not reach it.

**Sampled versus greedy actions.** Every saved checkpoint, on the same 100 held-out episodes:

| Checkpoint (step) | Sampled: mean +/- sd | Sampled: goal reached | Greedy: mean +/- sd | Greedy: goal reached |
| --- | --- | --- | --- | --- |
| 81,920 | -155.9 +/- 34.7 | 100 | -87.4 +/- 23.1 | 100 |
| 163,840 | -111.7 +/- 18.5 | 100 | -85.4 +/- 16.1 | 100 |
| 245,760 (`best.pt`) | -109.3 +/- 38.8 | 100 | -127.6 +/- 120.8 | 91 |
| 327,680 | -106.0 +/- 27.7 | 100 | -500.0 +/- 0.0 | 0 |

Sampling improves steadily from checkpoint to checkpoint. Greedy (argmax) play does not: it beats sampling early, then at 327,680 steps it never reaches the goal within the 500-step limit. The trust region bounds how much the action *probabilities* change in each update, not which action is the most likely, so the argmax can flip wherever two actions are close. The Acrobot config therefore evaluates by sampling (`eval_deterministic: false`), and the GIF tool takes `--stochastic`.

**BipedalWalker (continuous) is the harder case.** Vanilla TRPO at 2M steps learns a stable stance that does not fall (deterministic evaluation -34.9 +/- 1.8, every episode ends at the 1,600-step limit) but not a forward-walking gait; the task counts as solved at 300. This matches the literature: TRPO is robust but sample-hungry on locomotion, where PPO and SAC do better. Here the line search shrank the step in 23 of the 122 updates. Its demo is included below for contrast.

<p align="center">
  <img src="assets/trpo_bipedalwalker.gif" width="380" alt="TRPO BipedalWalker-v3 demo" />
</p>

<p align="center">
  <em>BipedalWalker-v3 (continuous): the highest-return of eight deterministic episodes from <code>best.pt</code>. A stable stance that avoids falling, but not yet a walking gait.</em>
</p>

### Training charts
Charts below are from the Acrobot showcase run.

<p align="center">
  <img src="assets/chart_01.png" alt="TRPO Acrobot episode return" width="720">
</p>

*The 10-episode training average climbs from -500 to about -100 and stays there.*

<p align="center">
  <img src="assets/chart_02.png" alt="TRPO policy and value loss" width="720">
</p>

*Policy surrogate loss and value loss (half the mean squared error). The policy loss is measured before each step, where the probability ratio is 1 and the normalized advantages average 0, so it stays near zero by construction. The value loss falls from 128 to 60 as returns become more predictable.*

<p align="center">
  <img src="assets/chart_03.png" alt="TRPO KL and entropy diagnostics" width="720">
</p>

*Trust-region diagnostics: the KL of every accepted update stays between 0.0032 and 0.0069, under `max_kl = 0.01`, while policy entropy falls from 1.09 to 0.44 as the policy sharpens.*

For the continuous run, the BipedalWalker return curve is below for reference.

<p align="center">
  <img src="assets/bipedalwalker_return.png" alt="TRPO BipedalWalker return" width="640">
</p>

## References
- Schulman et al., Trust Region Policy Optimization, ICML 2015 https://arxiv.org/abs/1502.05477
- Schulman et al., High-Dimensional Continuous Control Using Generalized Advantage Estimation, ICLR 2016 https://arxiv.org/abs/1506.02438
- OpenAI Spinning Up TRPO: https://spinningup.openai.com/en/latest/algorithms/trpo.html
