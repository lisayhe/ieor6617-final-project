import json
import logging
import os
import pprint
import re
import sys
from typing import List, Optional, Tuple

import hydra
import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig, OmegaConf
from transformers import set_seed
from transformers.utils import logging as transformers_logging
from trl import ModelConfig, get_peft_config

from es_trainer import (
    ESConfig,
    ESTrainer,
    EhrlichGenerationObjective,
    ParticleTracker,
)
from finetune_utils import load_test_fn_from_file, wandb_setup
from model_client import ModelClient

logger = logging.getLogger(__name__)

_PLAIN_MODULE_NAME = re.compile(r"\w+(?:\.\w+)*")


def normalize_peft_target_modules(peft_config) -> None:
    targets = getattr(peft_config, "target_modules", None)
    if not isinstance(targets, str) or targets == "all-linear":
        return
    if not _PLAIN_MODULE_NAME.fullmatch(targets):
        return
    peft_config.target_modules = {targets}
    logger.info(
        "Re-wrapped target_modules %r into a set. trl unwraps single-element lists, "
        "and peft matches a bare string as a whole-key regex instead of by suffix.",
        targets,
    )


def load_seed_particles(
    data_fp: str,
    num_prompts: int,
    seed: int,
    lower_score_particle_field: str = "lower_score_particle",
    lower_score_field: str = "lower_score",
) -> Tuple[List[List[int]], List[Optional[float]]]:
    df = pd.read_json(data_fp, orient="records", lines=True)
    df = df.loc[~df[lower_score_particle_field].map(tuple).duplicated()]

    def _as_float(x):
        try:
            return float(x)
        except (TypeError, ValueError):
            return float("inf")

    df["_score"] = df[lower_score_field].map(_as_float)
    df = df[np.isfinite(df["_score"])]
    if len(df) == 0:
        raise ValueError(
            f"No finite-scoring rows in {data_fp}; cannot build an ES objective."
        )

    half = max(1, num_prompts // 2)
    best = df.nsmallest(half, "_score")
    remainder = df.drop(best.index)
    n_random = min(len(remainder), num_prompts - len(best))
    if n_random > 0:
        rand = remainder.sample(n=n_random, random_state=seed)
        chosen = pd.concat([best, rand])
    else:
        chosen = best

    particles = [
        [int(x) for x in row] for row in chosen[lower_score_particle_field].tolist()
    ]
    scores = [float(s) for s in chosen["_score"].tolist()]
    if len(particles) < num_prompts:
        logger.warning(
            "Asked for %d objective prompts but only %d distinct particles are "
            "available in %s. F(theta) will be measured on %d prompts.",
            num_prompts,
            len(particles),
            data_fp,
            len(particles),
        )
    else:
        logger.info("Objective prompt set: %d particles.", len(particles))
    return particles, scores


@hydra.main(config_path="config/pref_tuning", config_name="pythia-es")
def main(cfg: DictConfig):
    wandb_setup(cfg)
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
        level=cfg.log_level.upper(),
        force=True,
    )
    logger.info(
        "Running %s with:\n%s", __file__, pprint.pformat(OmegaConf.to_container(cfg))
    )

    cfg_dict = OmegaConf.to_container(cfg)
    es_config = ESConfig(**cfg_dict["es_config"])
    model_config = ModelConfig(**cfg_dict["model_config"])

    set_seed(es_config.seed)
    transformers_logging.enable_default_handler()
    transformers_logging.enable_propagation()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch_dtype = (
        model_config.torch_dtype
        if model_config.torch_dtype in ["auto", None]
        else getattr(torch, model_config.torch_dtype)
    )
    model_client = ModelClient(
        model_config.model_name_or_path,
        logger=logger,
        device=device,
        attn_implementation=model_config.attn_implementation,
        torch_dtype=torch_dtype,
    )
    model, tokenizer = model_client.model, model_client.tokenizer
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    peft_config = get_peft_config(model_config)
    if peft_config is None:
        raise ValueError(
            "es.py requires model_config.use_peft=true: theta is the LoRA adapter. "
            "Perturbing full model weights is not supported."
        )
    normalize_peft_target_modules(peft_config)
    from peft import get_peft_model

    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()
    targeted = sorted(set(getattr(model.base_model, "targeted_module_names", []) or []))
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if n_trainable == 0:
        raise ValueError(
            f"LoRA attached to no parameters (target_modules="
            f"{peft_config.target_modules!r}). theta would be empty."
        )
    logger.info(
        "LoRA attached to %d modules (%d trainable parameters). Sample: %s",
        len(targeted),
        n_trainable,
        targeted[:4],
    )
    model.to(device)

    for p in model.parameters():
        p.requires_grad_(p.requires_grad)

    test_fn = load_test_fn_from_file(cfg.test_fn_fp, cfg.test_fn_type)
    particles, scores = load_seed_particles(
        cfg.data_fp,
        num_prompts=es_config.num_objective_prompts,
        seed=es_config.seed,
    )
    logger.info(
        "Built ES objective from %d seed particles (best seed score %.4f).",
        len(particles),
        min(scores),
    )
    tracker = ParticleTracker(test_fn)
    objective = EhrlichGenerationObjective(
        model=model,
        tokenizer=tokenizer,
        test_fn=test_fn,
        seed_particles=particles,
        seed_scores=scores,
        cfg=es_config,
        tracker=tracker,
    )

    trainer = ESTrainer(
        model=model, tokenizer=tokenizer, objective=objective, cfg=es_config
    )
    history = trainer.train()
    output_dir = trainer.save_model(es_config.output_dir)

    summary = {
        "run_name": es_config.run_name,
        "best_fitness": trainer.best_value,
        "num_steps": es_config.num_es_steps,
        "population_size": es_config.population_size,
        "learn_sigma": es_config.learn_sigma,
        "rank_shaping": es_config.rank_shaping,
        "d_trainable": trainer.d,
        "final_sigma_mean": float(trainer.sigma.mean().item()),
        "best_regret": tracker.best_regret_so_far,
        "best_particle": tracker.best_particle,
        "oracle_calls": tracker.oracle_calls,
        "total_generated": tracker.total_generated,
        "num_distinct_particles": len(tracker.cache),
    }
    with open(os.path.join(output_dir, "es_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    logger.info("ES finished: %s", summary)

    if cfg.get("s3_output_dir") not in (None, "null"):
        import s3fs

        s3_output_dir = cfg.s3_output_dir
        if not s3_output_dir.endswith("/"):
            s3_output_dir += "/"
        s3 = s3fs.S3FileSystem()
        for fn in os.listdir(output_dir):
            if fn.startswith("checkpoint-"):
                continue
            fp = os.path.join(output_dir, fn)
            logger.info("Copying %s to %s...", fp, s3_output_dir)
            s3.put(fp, s3_output_dir, recursive=os.path.isdir(fp))


if __name__ == "__main__":
    main()
