"""Blackbox (derivative-free) optimization of the LLOME inner loop.

This module replaces the gradient-based inner loop (SFT / DPO / MargE) with gradient
ASCENT on the Gaussian smoothing of the task objective. For an objective
F : R^d -> R, the Gaussian smoothing and its gradient are

    F_sigma(theta)      = E_{g ~ N(0, I_d)} [ F(theta + sigma * g) ]                  (Eq. 9)
    grad F_sigma(theta) = (1 / sigma) * E_{g ~ N(0, I_d)} [ F(theta + sigma*g) g ]    (Eq. 10)

The expectation in Eq. 10 is never computed exactly; it is approximated by Monte Carlo
over a population of perturbations. No backpropagation happens anywhere in this file --
every objective evaluation is a forward-only `generate()` call.

Layering (one reason per layer):

    NESOptimizer                 pure numerics. Operates on a flat torch vector and an
                                 arbitrary `objective_fn(theta) -> float`. Knows nothing
                                 about LLMs, which is what lets es_trainer_test.py check
                                 it against closed-form objectives.

    EhrlichGenerationObjective   the blackbox F. Generates particles with the current
                                 policy and scores them through the same oracle the rest
                                 of the repo uses (`get_ehrlich_metrics_for_outputs`).

    ESTrainer                    glue: owns the PEFT model, maps its LoRA parameters to
                                 and from the flat vector, drives the loop, checkpoints.

Design decisions, and why:

theta = LoRA adapter parameters
    Perturbing all weights of a 2.8B model is hopeless for a Monte Carlo estimator. The
    base model is frozen and only the LoRA A/B matrices form theta, which puts d at
    roughly 1e5 and makes a per-coordinate (diagonal) search distribution affordable.

F(theta) = quality of the particles the perturbed policy generates
    This removes the reward-model mismatch that MargE's pairwise surrogate introduces:
    we optimize generation quality against the oracle directly.

Learned search distribution (separable NES)
    The isotropic N(0, I_d) of Eq. 9/10 is the `learn_sigma: false` baseline. With
    `learn_sigma: true` we carry a per-coordinate sigma vector and update it by natural
    gradient ascent (Wierstra et al., "Natural Evolution Strategies"), i.e. the sampling
    distribution N(0, diag(sigma^2)) is learned alongside theta. O(d) memory, so it
    scales to the LoRA parameter count where a full covariance would not.

Variance reduction -- all three matter more than the learning rate:
    * antithetic pairs: evaluate theta + sigma*g and theta - sigma*g together
    * common random numbers: identical prompt batch AND identical sampling seed for
      every member of the population, so differences in F reflect the perturbation
      rather than sampling noise
    * rank-based fitness shaping: use the ORDER of the population's fitnesses, not the
      raw values. Essential here, not optional -- Ehrlich scores are heavily quantized
      (a short GA run produces only a handful of distinct finite values), so raw
      fitness-weighted gradients are badly conditioned.
"""

import copy
import json
import logging
import math
import os
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from finetune_utils import (
    formatting_texts_func_edit_pairs,
    get_ehrlich_metrics_for_outputs,
    parse_particle_and_score,
    truncate_after_right_bracket,
)

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------------------
# score convention
# --------------------------------------------------------------------------------------
# The generator writes ehrlich.jsonl with negate=true, so every score in this repo is the
# NEGATED paper score:  score_repo = -f_paper,  with +inf marking an infeasible particle.
# The paper defines regret(y) = 1 - f(y) (p. 7) and sets f = 0 for infeasible particles
# (p. 6), which in repo units is:
REGRET_INFEASIBLE = 1.0


def regret_from_score(score: Optional[float]) -> float:
    """Paper regret (p. 7) from a repo-convention score. Lower is better; 0 is optimal."""
    if score is None:
        return REGRET_INFEASIBLE
    score = float(score)
    if math.isinf(score) or math.isnan(score):
        return REGRET_INFEASIBLE
    return 1.0 + score  # = 1 - f_paper, since score_repo = -f_paper


@dataclass
class ESConfig:
    """Configuration for :class:`NESOptimizer` and :class:`ESTrainer`.

    Deliberately NOT a subclass of transformers' TrainingArguments: there is no
    optimizer, no backward pass and no dataloader here, so inheriting that surface would
    advertise dozens of knobs that do nothing.
    """

    # ----- output -------------------------------------------------------------
    output_dir: str = "???"
    run_name: str = "es"
    seed: int = 0
    log_level: str = "info"

    # ----- search loop --------------------------------------------------------
    num_es_steps: int = 50
    population_size: int = 32  # total evaluations per step; rounded down to even
    sigma_init: float = 0.02
    lr_theta: float = 0.05
    lr_sigma: float = 0.02

    # The bonus question: isotropic N(0, I_d) vs a learned distribution.
    #   learn_sigma: false -> plain Gaussian-smoothing ascent, Eq. 9/10 verbatim
    #   learn_sigma: true  -> separable NES, N(0, diag(sigma^2)) learned alongside theta
    learn_sigma: bool = True
    sigma_min: float = 1e-4
    sigma_max: float = 1.0

    # rank_shaping=false reproduces the literal Eq. 10 estimator (raw F as weights).
    rank_shaping: bool = True
    antithetic: bool = True

    # ----- objective ----------------------------------------------------------
    num_objective_prompts: int = 32  # prompts held fixed across the whole run (CRN)
    objective_batch_size: int = 16
    max_new_tokens: int = 256
    generation_temperature: float = 1.0
    generation_do_sample: bool = True
    common_random_numbers: bool = True
    eval_seed: int = 1234

    # Scalarization weights for F. The Ehrlich reward (a loss improvement) is of order
    # 1e-2 while the rate terms live in [0, 1], hence reward_scale -- without it the
    # reward term is invisible next to the rates. These are a starting point sized from
    # the magnitudes the GA actually produces; they are NOT tuned, and should be swept.
    reward_weight: float = 1.0
    reward_scale: float = 100.0
    feasible_weight: float = 1.0
    parsable_weight: float = 0.5
    repeat_penalty: float = 0.5

    # ----- bookkeeping --------------------------------------------------------
    eval_every: int = 1
    save_every: int = 10
    keep_best: bool = True  # restore the best-seen theta before the final save


# --------------------------------------------------------------------------------------
# fitness shaping
# --------------------------------------------------------------------------------------
def rank_utilities(fitnesses: np.ndarray) -> np.ndarray:
    """NES rank-based utilities; the highest fitness gets the largest weight.

    u_i = max(0, log(n/2 + 1) - log(rank_i)), normalized to sum to 1, then centered by
    subtracting 1/n so the weights sum to zero. That centering is a baseline: it is what
    keeps the update from drifting when every member has similar fitness.
    """
    n = len(fitnesses)
    order = np.argsort(-np.asarray(fitnesses, dtype=np.float64), kind="stable")
    utilities = np.zeros(n, dtype=np.float64)
    denom = 0.0
    for rank, idx in enumerate(order, start=1):
        u = max(0.0, math.log(n / 2.0 + 1.0) - math.log(rank))
        utilities[idx] = u
        denom += u
    if denom > 0:
        utilities /= denom
    utilities -= 1.0 / n
    return utilities


def _json_safe(value: Any) -> Any:
    """Convert a metric value into something `json.dumps` can emit as valid JSON.

    Non-finite floats become null: `json.dumps(float("nan"))` produces a bare `NaN`
    token, which Python will read back but which is NOT valid JSON and which
    pandas.read_json and jq both reject.
    """
    if value is None:
        return None
    if isinstance(value, (bool, str)):
        return value
    if np.isscalar(value):
        try:
            as_float = float(value)
        except (TypeError, ValueError):
            return value
        return None if (math.isnan(as_float) or math.isinf(as_float)) else as_float
    return value


def centered_fitness(fitnesses: np.ndarray) -> np.ndarray:
    """Literal Eq. 10 weights: raw F, mean-centered and scaled to unit std.

    Centering is a control variate (unbiased, because the g's are zero-mean); the std
    scaling keeps lr_theta on a comparable footing with the rank-shaped path.
    """
    f = np.asarray(fitnesses, dtype=np.float64).copy()
    f -= f.mean()
    std = f.std()
    if std > 1e-12:
        f /= std
    return f


# --------------------------------------------------------------------------------------
# the numerical core
# --------------------------------------------------------------------------------------
class NESOptimizer:
    """Separable NES / Gaussian-smoothing ascent on a flat parameter vector.

    Deliberately free of any LLM dependency so it can be exercised against closed-form
    objectives (see es_trainer_test.py). `objective_fn` must MAXIMIZE: it takes a 1-D
    tensor and returns a float.
    """

    def __init__(self, theta0: torch.Tensor, cfg: ESConfig):
        self.cfg = cfg
        self.theta = theta0.detach().clone()
        self.d = self.theta.numel()
        self.sigma = torch.full_like(self.theta, float(cfg.sigma_init))
        self.generator = torch.Generator(device="cpu").manual_seed(cfg.seed)
        self.num_evaluations = 0

    def _draw_population(self) -> torch.Tensor:
        """Return an (n, d) matrix of standard-normal perturbations."""
        cfg = self.cfg
        n = cfg.population_size - (cfg.population_size % 2)
        half = n // 2
        base = torch.randn(
            (half, self.d), generator=self.generator, dtype=self.theta.dtype
        )
        if cfg.antithetic:
            # Mirrored pairs: the odd-order terms of F cancel in the difference, which
            # is where most of the estimator's variance lives.
            return torch.cat([base, -base], dim=0)
        extra = torch.randn(
            (half, self.d), generator=self.generator, dtype=self.theta.dtype
        )
        return torch.cat([base, extra], dim=0)

    def step(
        self, objective_fn: Callable[[torch.Tensor], float]
    ) -> Dict[str, Any]:
        """One ES iteration. Returns diagnostics; mutates self.theta / self.sigma."""
        cfg = self.cfg
        noise = self._draw_population()
        n = noise.shape[0]

        fitnesses = np.empty(n, dtype=np.float64)
        for k in range(n):
            candidate = self.theta + self.sigma * noise[k].to(self.theta.device)
            fitnesses[k] = float(objective_fn(candidate))
        self.num_evaluations += n

        if cfg.rank_shaping:
            weights = rank_utilities(fitnesses)
        else:
            weights = centered_fitness(fitnesses) / float(n)
        w = torch.as_tensor(weights, dtype=self.theta.dtype)

        # ---- theta update: the Monte Carlo estimate of Eq. 10 --------------------
        # grad F_sigma ~ (1/sigma) E[F(theta + sigma g) g]. In the natural-gradient
        # (NES) form the 1/sigma cancels and the ascent direction is sigma (*) sum_k w_k g_k.
        grad_theta = (w.unsqueeze(1) * noise).sum(dim=0).to(self.theta.device)
        self.theta = self.theta + cfg.lr_theta * self.sigma * grad_theta

        # ---- sigma update: separable NES ----------------------------------------
        # sigma <- sigma * exp(lr_sigma / 2 * sum_k w_k (g_k^2 - 1)).
        # Coordinates whose perturbations correlate with high fitness get a WIDER search;
        # the rest contract. This is the learned distribution, in its O(d) form.
        sigma_grad_norm = 0.0
        if cfg.learn_sigma:
            grad_sigma = (
                (w.unsqueeze(1) * (noise**2 - 1.0)).sum(dim=0).to(self.sigma.device)
            )
            sigma_grad_norm = float(grad_sigma.norm().item())
            self.sigma = self.sigma * torch.exp(0.5 * cfg.lr_sigma * grad_sigma)
            self.sigma = self.sigma.clamp(cfg.sigma_min, cfg.sigma_max)

        return {
            "pop_fitness_mean": float(fitnesses.mean()),
            "pop_fitness_max": float(fitnesses.max()),
            "pop_fitness_min": float(fitnesses.min()),
            "pop_fitness_std": float(fitnesses.std()),
            "sigma_mean": float(self.sigma.mean().item()),
            "sigma_max": float(self.sigma.max().item()),
            "sigma_min": float(self.sigma.min().item()),
            "sigma_grad_norm": sigma_grad_norm,
            "theta_norm": float(self.theta.norm().item()),
            "num_evaluations": n,
        }

    def estimate_gradient(
        self, objective_fn: Callable[[torch.Tensor], float]
    ) -> torch.Tensor:
        """Eq. 10 verbatim, without touching state. Used by the tests."""
        noise = self._draw_population()
        n = noise.shape[0]
        fitnesses = torch.tensor(
            [
                float(objective_fn(self.theta + self.sigma * noise[k]))
                for k in range(n)
            ],
            dtype=self.theta.dtype,
        )
        # (1 / sigma) * mean_k [ F_k * g_k ], elementwise in sigma
        return (fitnesses.unsqueeze(1) * noise).mean(dim=0) / self.sigma


# --------------------------------------------------------------------------------------
# instrumentation for the paper's figures
# --------------------------------------------------------------------------------------
class ParticleTracker:
    """Records every particle the policy generates, and caches oracle scores.

    Exists for two reasons:

    1. **The paper's plots need it.** Fig. 2a (min regret vs test-function evaluations),
       Fig. 3a (% unique) and Fig. 3b (% of unique that are feasible) are all cumulative
       over every sequence the method ever generated. The ES loop otherwise only keeps
       per-step aggregates and would lose that.

    2. **It makes the oracle count honest, and smaller.** Common random numbers mean the
       same prompt set is re-used at every population member, so the policy re-emits the
       same particles constantly. Scoring through a cache means `oracle_calls` counts
       DISTINCT particles actually sent to the oracle, which is the number comparable to
       the paper's k = 2000 budget (Alg. 1, line 12) -- not the raw generation count.
    """

    def __init__(self, test_fn, keep_particles: bool = True):
        self.test_fn = test_fn
        self.keep_particles = keep_particles
        self.cache: Dict[Tuple[int, ...], float] = {}
        self.oracle_calls = 0  # cache misses == distinct particles scored
        self.total_generated = 0
        self.num_parsable = 0
        self.best_score = float("inf")  # repo convention: lower is better
        self.best_particle: Optional[List[int]] = None
        self._marks = {"generated": 0, "parsable": 0, "oracle": 0}
        self._step_particles: List[Tuple[int, ...]] = []
        self._step_hammings: List[float] = []

    @property
    def best_regret_so_far(self) -> float:
        return regret_from_score(self.best_score)

    # ----- scoring --------------------------------------------------------
    def score(self, particle: Sequence[int]) -> float:
        """Oracle score with memoization. Only a cache MISS counts as an oracle call."""
        key = tuple(int(x) for x in particle)
        if key in self.cache:
            return self.cache[key]
        value = float(self.test_fn(torch.LongTensor([list(key)])).item())
        self.cache[key] = value
        self.oracle_calls += 1
        if value < self.best_score:
            self.best_score = value
            self.best_particle = list(key)
        return value

    # ----- observation ----------------------------------------------------
    def observe(
        self, outputs: Sequence[str], seed_particles: Optional[Sequence[Sequence[int]]] = None
    ) -> None:
        """Parse one batch of generations and fold them into the running stats."""
        for i, raw in enumerate(outputs):
            self.total_generated += 1
            text = truncate_after_right_bracket(raw)
            parsed = parse_particle_and_score(text, self.test_fn)
            if parsed is None:
                continue
            particle, _ = parsed
            self.num_parsable += 1
            self.score(particle)  # routes through the cache
            key = tuple(int(x) for x in particle)
            if self.keep_particles:
                self._step_particles.append(key)
            if seed_particles is not None and i < len(seed_particles):
                seed = seed_particles[i]
                if len(seed) == len(particle):
                    self._step_hammings.append(
                        sum(a != b for a, b in zip(seed, particle)) / len(particle)
                    )

    # ----- per-step snapshot ----------------------------------------------
    def begin_step(self) -> None:
        self._marks = {
            "generated": self.total_generated,
            "parsable": self.num_parsable,
            "oracle": self.oracle_calls,
        }
        self._step_particles = []
        self._step_hammings = []

    def snapshot(self) -> Dict[str, Any]:
        """Cumulative + this-step statistics, in the shape the paper's figures want."""
        step_generated = self.total_generated - self._marks["generated"]
        step_unique = len(set(self._step_particles))
        step_feasible_unique = sum(
            1 for p in set(self._step_particles) if math.isfinite(self.cache.get(p, float("inf")))
        )
        cum_feasible = sum(1 for v in self.cache.values() if math.isfinite(v))
        return {
            # cumulative -- these drive Fig. 2a / 3a / 3b analogues
            "cum_oracle_calls": self.oracle_calls,
            "cum_generated": self.total_generated,
            "cum_unique": len(self.cache),
            "cum_feasible_unique": cum_feasible,
            "best_score_so_far": (
                None if math.isinf(self.best_score) else self.best_score
            ),
            "best_regret_so_far": regret_from_score(self.best_score),
            # this step
            "step_generated": step_generated,
            "step_oracle_calls": self.oracle_calls - self._marks["oracle"],
            "step_pct_parsable": (
                (self.num_parsable - self._marks["parsable"]) / step_generated
                if step_generated
                else None
            ),
            "step_pct_unique": (
                step_unique / step_generated if step_generated else None
            ),
            "step_pct_feasible_of_unique": (
                step_feasible_unique / step_unique if step_unique else None
            ),
            "step_mean_hamming": (
                sum(self._step_hammings) / len(self._step_hammings)
                if self._step_hammings
                else None
            ),
        }

    def dump(self, path: str) -> str:
        """Write every distinct particle scored, with its score, regret and feasibility."""
        with open(path, "w", encoding="utf-8") as fh:
            for particle, score in self.cache.items():
                fh.write(
                    json.dumps(
                        {
                            "particle": list(particle),
                            "score": None if math.isinf(score) else score,
                            "regret": regret_from_score(score),
                            "feasible": bool(math.isfinite(score)),
                        }
                    )
                    + "\n"
                )
        return path


# --------------------------------------------------------------------------------------
# the blackbox objective
# --------------------------------------------------------------------------------------
class EhrlichGenerationObjective:
    """F(theta): generate particles with the current policy and score them.

    The prompt set and the sampling seed are fixed at construction, so repeated calls at
    the same theta return the same value. That determinism is what makes the finite
    difference in Eq. 10 meaningful -- without it, generation noise swamps the signal
    from sigma * g.
    """

    def __init__(
        self,
        model,
        tokenizer,
        test_fn,
        seed_particles: Sequence[Sequence[int]],
        seed_scores: Sequence[Optional[float]],
        cfg: ESConfig,
        tracker: Optional["ParticleTracker"] = None,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.test_fn = test_fn
        self.cfg = cfg
        # Optional: records every generation for the cumulative regret / uniqueness
        # curves. None disables tracking entirely (used by the unit tests).
        self.tracker = tracker
        self.seed_particles = [list(map(int, p)) for p in seed_particles]
        self.seed_scores = list(seed_scores)

        # Built with the repo's own prompt builder so the ES policy sees exactly the
        # format SFT / MargE trained on.
        self.prompts = formatting_texts_func_edit_pairs(
            {"higher_score_particle": self.seed_particles},
            include_target=False,
            higher_score_particle_field="higher_score_particle",
        )
        # The "dataset" get_ehrlich_metrics_for_outputs expects: it only indexes and
        # iterates, so a list of dicts suffices. We pass the raw particle (not the
        # formatted string) so its %_repeated_input metric compares like with like and we
        # can penalize the policy for echoing its prompt.
        self.metric_dataset = [
            {"particle": p, "score": s}
            for p, s in zip(self.seed_particles, self.seed_scores)
        ]
        self.last_metrics: Dict[str, Any] = {}

    @torch.no_grad()
    def _generate(self) -> List[str]:
        device = next(self.model.parameters()).device
        outputs: List[str] = []
        for start in range(0, len(self.prompts), self.cfg.objective_batch_size):
            batch = self.prompts[start : start + self.cfg.objective_batch_size]
            enc = self.tokenizer(batch, return_tensors="pt", padding=True)
            input_ids = enc.input_ids.to(device)
            attention_mask = enc.attention_mask.to(device)
            if self.cfg.common_random_numbers:
                # Same seed for every population member -> common random numbers.
                torch.manual_seed(self.cfg.eval_seed + start)
            gen = self.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=self.cfg.max_new_tokens,
                do_sample=self.cfg.generation_do_sample,
                temperature=self.cfg.generation_temperature,
                pad_token_id=self.tokenizer.pad_token_id,
            )
            outputs.extend(
                self.tokenizer.batch_decode(
                    gen[:, input_ids.shape[-1] :],
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=True,
                )
            )
        return outputs

    def __call__(self) -> Tuple[float, Dict[str, Any]]:
        outputs = self._generate()
        if self.tracker is not None:
            self.tracker.observe(outputs, self.seed_particles)
        metrics = get_ehrlich_metrics_for_outputs(
            self.metric_dataset,
            self.test_fn,
            outputs,
            input_field_name="particle",
            input_score_field_name="score",
        )
        self.last_metrics = metrics
        return self.scalarize(metrics), metrics

    def scalarize(self, metrics: Dict[str, Any]) -> float:
        """Collapse the metric dict into the scalar F the optimizer ascends.

        Why not just avg_reward: get_ehrlich_rewards clips at 0, so a policy that never
        improves on its prompt scores a flat 0 and the ES gradient vanishes. The parsable
        and feasible rates are dense in [0, 1] and give the search something to climb
        before any reward signal appears.
        """
        cfg = self.cfg

        def _finite(key: str, default: float = 0.0) -> float:
            v = metrics.get(key, default)
            if v is None:
                return default
            v = float(v)
            return default if (math.isnan(v) or math.isinf(v)) else v

        return float(
            cfg.reward_weight * cfg.reward_scale * _finite("avg_reward")
            + cfg.feasible_weight * _finite("%_feasible")
            + cfg.parsable_weight * _finite("%_parsable")
            - cfg.repeat_penalty * _finite("%_repeated_input")
        )


# --------------------------------------------------------------------------------------
# glue
# --------------------------------------------------------------------------------------
class ESTrainer:
    """Drives :class:`NESOptimizer` over the LoRA parameters of a PEFT-wrapped model.

    Only parameters with requires_grad=True (the LoRA A/B matrices) are perturbed; the
    base model is frozen.
    """

    def __init__(
        self,
        model,
        tokenizer,
        objective: EhrlichGenerationObjective,
        cfg: ESConfig,
        callbacks: Optional[List[Callable[[int, Dict[str, Any]], None]]] = None,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.objective = objective
        self.cfg = cfg
        self.callbacks = callbacks or []
        # The objective owns the tracker (it is what sees the generations); the trainer
        # just borrows it to snapshot per step and dump at the end.
        self.tracker = getattr(objective, "tracker", None)

        self.model.eval()  # no dropout: it would act as uncontrolled objective noise
        self.params = [p for p in self.model.parameters() if p.requires_grad]
        if not self.params:
            raise ValueError(
                "No trainable parameters found. ESTrainer expects a PEFT/LoRA-wrapped "
                "model so that theta is the adapter, not the whole network. Set "
                "model_config.use_peft=true in your config."
            )
        theta0 = parameters_to_vector(self.params).detach().clone()
        self.optimizer = NESOptimizer(theta0, cfg)

        self.history: List[Dict[str, Any]] = []
        self.best_value = -float("inf")
        self.best_theta = theta0.clone()

        logger.info(
            "ESTrainer: d=%d trainable params, population=%d, learn_sigma=%s, "
            "rank_shaping=%s, antithetic=%s",
            self.optimizer.d,
            cfg.population_size,
            cfg.learn_sigma,
            cfg.rank_shaping,
            cfg.antithetic,
        )

    # convenience passthroughs so callers do not reach into .optimizer
    @property
    def theta(self) -> torch.Tensor:
        return self.optimizer.theta

    @property
    def sigma(self) -> torch.Tensor:
        return self.optimizer.sigma

    @property
    def d(self) -> int:
        return self.optimizer.d

    # ----- parameter plumbing -------------------------------------------------
    def _set_theta(self, theta: torch.Tensor) -> None:
        vector_to_parameters(theta, self.params)

    def _objective_fn(self, theta: torch.Tensor) -> float:
        self._set_theta(theta)
        value, _ = self.objective()
        return value

    # ----- loop ---------------------------------------------------------------
    def train(self) -> List[Dict[str, Any]]:
        os.makedirs(self.cfg.output_dir, exist_ok=True)
        history_fp = os.path.join(self.cfg.output_dir, "es_history.jsonl")

        init_value = self._objective_fn(self.optimizer.theta)
        self.best_value = init_value
        self.best_theta = self.optimizer.theta.clone()
        logger.info("ES step 0 (initial): F(theta_0) = %.6f", init_value)
        self.history.append({"step": 0, "center_fitness": init_value, "initial": True})

        for step_idx in range(1, self.cfg.num_es_steps + 1):
            t0 = time.time()
            if self.tracker is not None:
                self.tracker.begin_step()
            record = self.optimizer.step(self._objective_fn)
            record["step"] = step_idx
            record["eval_seconds"] = time.time() - t0

            # A degenerate population means the search is blind; surface it loudly rather
            # than letting the run look healthy while making no progress.
            if record["pop_fitness_std"] < 1e-9:
                logger.warning(
                    "Step %d: every population member scored %.6f. The objective is flat "
                    "-- ES cannot make progress. Raise sigma_init, widen the prompt set, "
                    "or increase the weight on the dense (%%_parsable / %%_feasible) terms.",
                    step_idx,
                    record["pop_fitness_mean"],
                )

            if step_idx % max(1, self.cfg.eval_every) == 0:
                center_value, center_metrics = (
                    self._objective_fn(self.optimizer.theta),
                    self.objective.last_metrics,
                )
                record["center_fitness"] = center_value
                for key, val in center_metrics.items():
                    # get_ehrlich_metrics_for_outputs returns np.nan when a rate has an
                    # empty denominator. json.dumps would write a bare `NaN` token, which
                    # is invalid JSON and makes es_history.jsonl unreadable by
                    # pandas.read_json / jq. Normalize to null instead.
                    record[f"center/{key}"] = _json_safe(val)
                if center_value > self.best_value:
                    self.best_value = center_value
                    self.best_theta = self.optimizer.theta.clone()
                    record["new_best"] = True
            else:
                self._set_theta(self.optimizer.theta)

            # Cumulative generation statistics -- these are what the regret /
            # uniqueness / feasibility figures are built from.
            if self.tracker is not None:
                record.update(self.tracker.snapshot())

            self.history.append(record)
            logger.info(
                "ES step %d/%d | pop mean %.4f max %.4f | center %s | sigma_mean %.5f | %.1fs",
                step_idx,
                self.cfg.num_es_steps,
                record["pop_fitness_mean"],
                record["pop_fitness_max"],
                f"{record['center_fitness']:.4f}"
                if "center_fitness" in record
                else "-",
                record["sigma_mean"],
                record["eval_seconds"],
            )
            with open(history_fp, "w", encoding="utf-8") as fh:
                for row in self.history:
                    fh.write(json.dumps(row) + "\n")
            for cb in self.callbacks:
                cb(step_idx, record)
            if self.cfg.save_every and step_idx % self.cfg.save_every == 0:
                self.save_model(
                    os.path.join(self.cfg.output_dir, f"checkpoint-{step_idx}")
                )
                # Dump the tracker on the same cadence, not only at the end of train().
                # Every figure in the write-up (min regret vs oracle calls, % unique,
                # % feasible) is built from this file, so a run killed at step 99 of 100
                # previously produced a fitness curve and nothing else. Overwriting the
                # final path is safe: the dump at the end of train() rewrites it with the
                # complete record.
                if self.tracker is not None:
                    self.tracker.dump(
                        os.path.join(self.cfg.output_dir, "es_scored_particles.jsonl")
                    )

        if self.cfg.keep_best:
            logger.info(
                "Restoring best theta (F = %.6f) before final save.", self.best_value
            )
            self.optimizer.theta = self.best_theta.clone()
        self._set_theta(self.optimizer.theta)

        if self.tracker is not None:
            self.tracker.dump(
                os.path.join(self.cfg.output_dir, "es_scored_particles.jsonl")
            )
            logger.info(
                "Generated %d particles, %d distinct (%d oracle calls), best regret %.4f",
                self.tracker.total_generated,
                len(self.tracker.cache),
                self.tracker.oracle_calls,
                self.tracker.best_regret_so_far,
            )
        return self.history

    # ----- saving -------------------------------------------------------------
    def save_model(self, output_dir: str) -> str:
        """Save a FULL model, not a bare adapter.

        Downstream stages (`ModelClient`, `iterative_generation`, `score`) call
        `AutoModelForCausalLM.from_pretrained(dir)` and need a config.json plus weights.
        An adapter-only directory would break them, so the LoRA weights are merged into a
        copy of the base model first. The copy keeps `self.model` intact for the rest of
        the search.
        """
        os.makedirs(output_dir, exist_ok=True)
        self._set_theta(self.optimizer.theta)
        merged = copy.deepcopy(self.model)
        if hasattr(merged, "merge_and_unload"):
            merged = merged.merge_and_unload()
        merged.save_pretrained(output_dir)
        self.tokenizer.save_pretrained(output_dir)
        del merged
        logger.info("Saved merged model to %s", output_dir)
        return output_dir
