"""Gaussian smoothing of the task objective. For an objective F : R^d -> R,

    F_sigma(theta)      = E_{g ~ N(0, I_d)} [ F(theta + sigma * g) ]                  (Eq. 9)
    grad F_sigma(theta) = (1 / sigma) * E_{g ~ N(0, I_d)} [ F(theta + sigma*g) g ]    (Eq. 10)

The expectation in Eq. 10 is never computed exactly; it is approximated by Monte Carlo
over a population of perturbations.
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


REGRET_INFEASIBLE = 1.0


def regret_from_score(score: Optional[float]) -> float:
    if score is None:
        return REGRET_INFEASIBLE
    score = float(score)
    if math.isinf(score) or math.isnan(score):
        return REGRET_INFEASIBLE
    return 1.0 + score


@dataclass
class ESConfig:

    output_dir: str = "???"
    run_name: str = "es"
    seed: int = 0
    log_level: str = "info"

    num_es_steps: int = 50
    population_size: int = 32
    sigma_init: float = 0.02
    lr_theta: float = 0.05
    lr_sigma: float = 0.02

    learn_sigma: bool = True
    sigma_min: float = 1e-4
    sigma_max: float = 1.0

    rank_shaping: bool = True
    antithetic: bool = True

    num_objective_prompts: int = 32
    objective_batch_size: int = 16
    max_new_tokens: int = 256
    generation_temperature: float = 1.0
    generation_do_sample: bool = True
    common_random_numbers: bool = True
    eval_seed: int = 1234

    reward_weight: float = 1.0
    reward_scale: float = 100.0
    feasible_weight: float = 1.0
    parsable_weight: float = 0.5
    repeat_penalty: float = 0.5

    eval_every: int = 1
    save_every: int = 10
    keep_best: bool = True


def rank_utilities(fitnesses: np.ndarray) -> np.ndarray:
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
    f = np.asarray(fitnesses, dtype=np.float64).copy()
    f -= f.mean()
    std = f.std()
    if std > 1e-12:
        f /= std
    return f


class NESOptimizer:

    def __init__(self, theta0: torch.Tensor, cfg: ESConfig):
        self.cfg = cfg
        self.theta = theta0.detach().clone()
        self.d = self.theta.numel()
        self.sigma = torch.full_like(self.theta, float(cfg.sigma_init))
        self.generator = torch.Generator(device="cpu").manual_seed(cfg.seed)
        self.num_evaluations = 0

    def _draw_population(self) -> torch.Tensor:
        cfg = self.cfg
        n = cfg.population_size - (cfg.population_size % 2)
        half = n // 2
        base = torch.randn(
            (half, self.d), generator=self.generator, dtype=self.theta.dtype
        )
        if cfg.antithetic:
            return torch.cat([base, -base], dim=0)
        extra = torch.randn(
            (half, self.d), generator=self.generator, dtype=self.theta.dtype
        )
        return torch.cat([base, extra], dim=0)

    def step(
        self, objective_fn: Callable[[torch.Tensor], float]
    ) -> Dict[str, Any]:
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

        grad_theta = (w.unsqueeze(1) * noise).sum(dim=0).to(self.theta.device)
        self.theta = self.theta + cfg.lr_theta * self.sigma * grad_theta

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
        noise = self._draw_population()
        n = noise.shape[0]
        fitnesses = torch.tensor(
            [
                float(objective_fn(self.theta + self.sigma * noise[k]))
                for k in range(n)
            ],
            dtype=self.theta.dtype,
        )
        return (fitnesses.unsqueeze(1) * noise).mean(dim=0) / self.sigma


class ParticleTracker:

    def __init__(self, test_fn, keep_particles: bool = True):
        self.test_fn = test_fn
        self.keep_particles = keep_particles
        self.cache: Dict[Tuple[int, ...], float] = {}
        self.oracle_calls = 0
        self.total_generated = 0
        self.num_parsable = 0
        self.best_score = float("inf")
        self.best_particle: Optional[List[int]] = None
        self._marks = {"generated": 0, "parsable": 0, "oracle": 0}
        self._step_particles: List[Tuple[int, ...]] = []
        self._step_hammings: List[float] = []

    @property
    def best_regret_so_far(self) -> float:
        return regret_from_score(self.best_score)

    def score(self, particle: Sequence[int]) -> float:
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

    def observe(
        self, outputs: Sequence[str], seed_particles: Optional[Sequence[Sequence[int]]] = None
    ) -> None:
        for i, raw in enumerate(outputs):
            self.total_generated += 1
            text = truncate_after_right_bracket(raw)
            parsed = parse_particle_and_score(text, self.test_fn)
            if parsed is None:
                continue
            particle, _ = parsed
            self.num_parsable += 1
            self.score(particle)
            key = tuple(int(x) for x in particle)
            if self.keep_particles:
                self._step_particles.append(key)
            if seed_particles is not None and i < len(seed_particles):
                seed = seed_particles[i]
                if len(seed) == len(particle):
                    self._step_hammings.append(
                        sum(a != b for a, b in zip(seed, particle)) / len(particle)
                    )

    def begin_step(self) -> None:
        self._marks = {
            "generated": self.total_generated,
            "parsable": self.num_parsable,
            "oracle": self.oracle_calls,
        }
        self._step_particles = []
        self._step_hammings = []

    def snapshot(self) -> Dict[str, Any]:
        step_generated = self.total_generated - self._marks["generated"]
        step_unique = len(set(self._step_particles))
        step_feasible_unique = sum(
            1 for p in set(self._step_particles) if math.isfinite(self.cache.get(p, float("inf")))
        )
        cum_feasible = sum(1 for v in self.cache.values() if math.isfinite(v))
        return {
            "cum_oracle_calls": self.oracle_calls,
            "cum_generated": self.total_generated,
            "cum_unique": len(self.cache),
            "cum_feasible_unique": cum_feasible,
            "best_score_so_far": (
                None if math.isinf(self.best_score) else self.best_score
            ),
            "best_regret_so_far": regret_from_score(self.best_score),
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


class EhrlichGenerationObjective:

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
        self.tracker = tracker
        self.seed_particles = [list(map(int, p)) for p in seed_particles]
        self.seed_scores = list(seed_scores)

        self.prompts = formatting_texts_func_edit_pairs(
            {"higher_score_particle": self.seed_particles},
            include_target=False,
            higher_score_particle_field="higher_score_particle",
        )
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


class ESTrainer:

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
        self.tracker = getattr(objective, "tracker", None)

        self.model.eval()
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

    @property
    def theta(self) -> torch.Tensor:
        return self.optimizer.theta

    @property
    def sigma(self) -> torch.Tensor:
        return self.optimizer.sigma

    @property
    def d(self) -> int:
        return self.optimizer.d

    def _set_theta(self, theta: torch.Tensor) -> None:
        vector_to_parameters(theta, self.params)

    def _objective_fn(self, theta: torch.Tensor) -> float:
        self._set_theta(theta)
        value, _ = self.objective()
        return value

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
                    record[f"center/{key}"] = _json_safe(val)
                if center_value > self.best_value:
                    self.best_value = center_value
                    self.best_theta = self.optimizer.theta.clone()
                    record["new_best"] = True
            else:
                self._set_theta(self.optimizer.theta)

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

    def save_model(self, output_dir: str) -> str:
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
