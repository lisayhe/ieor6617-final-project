import json
import math
import os

import pytest
import torch
from holo.test_functions.closed_form import Ehrlich
from peft import LoraConfig, get_peft_model
from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers
from transformers import (
    AutoModelForCausalLM,
    GPTNeoXConfig,
    GPTNeoXForCausalLM,
    PreTrainedTokenizerFast,
)

from es_trainer import (
    ESConfig,
    ESTrainer,
    EhrlichGenerationObjective,
    ParticleTracker,
    regret_from_score,
)

EHRLICH_DIM = 8
EHRLICH_STATES = 8


def build_tokenizer() -> PreTrainedTokenizerFast:
    chars = sorted(set(list("0123456789[], \n<inc>")))
    vocab = {c: i for i, c in enumerate(chars)}
    vocab["<pad>"] = len(vocab)
    vocab["<eos>"] = len(vocab)
    tk = Tokenizer(models.WordLevel(vocab, unk_token=None))
    tk.pre_tokenizer = pre_tokenizers.Split(Regex("."), behavior="isolated")
    tk.decoder = decoders.Fuse()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tk, pad_token="<pad>", eos_token="<eos>"
    )
    tokenizer.padding_side = "left"
    return tokenizer


def build_model(vocab_size: int):
    cfg = GPTNeoXConfig(
        vocab_size=vocab_size,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
        max_position_embeddings=256,
    )
    return GPTNeoXForCausalLM(cfg)


def build_peft_model(vocab_size: int):
    model = build_model(vocab_size)
    lora = LoraConfig(
        r=4,
        lora_alpha=8,
        lora_dropout=0.0,
        target_modules=["query_key_value"],
        task_type="CAUSAL_LM",
    )
    return get_peft_model(model, lora)


@pytest.fixture(scope="module")
def pieces():
    torch.manual_seed(0)
    tokenizer = build_tokenizer()
    model = build_peft_model(len(tokenizer))
    model.eval()
    test_fn = Ehrlich(
        num_states=EHRLICH_STATES,
        dim=EHRLICH_DIM,
        num_motifs=2,
        motif_length=2,
        quantization=2,
        random_seed=0,
    )
    cfg = ESConfig(
        num_es_steps=2,
        population_size=4,
        num_objective_prompts=4,
        objective_batch_size=4,
        max_new_tokens=24,
        sigma_init=0.05,
        seed=0,
        eval_every=1,
        save_every=0,
    )
    particles = [[i % EHRLICH_STATES for i in range(EHRLICH_DIM)] for _ in range(4)]
    scores = [0.0] * 4
    objective = EhrlichGenerationObjective(
        model=model,
        tokenizer=tokenizer,
        test_fn=test_fn,
        seed_particles=particles,
        seed_scores=scores,
        cfg=cfg,
    )
    return model, tokenizer, objective, cfg


def test_lora_gives_a_nonempty_theta(pieces):
    model, tokenizer, objective, cfg = pieces
    trainer = ESTrainer(model, tokenizer, objective, cfg)
    assert trainer.d > 0
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trainable, "no trainable params"
    assert all("lora" in n.lower() for n in trainable), trainable


def test_trainer_rejects_a_model_without_adapters(pieces):
    _, tokenizer, objective, cfg = pieces
    bare = build_model(len(tokenizer))
    for p in bare.parameters():
        p.requires_grad_(False)
    with pytest.raises(ValueError, match="use_peft"):
        ESTrainer(bare, tokenizer, objective, cfg)


def test_theta_roundtrips_through_the_model(pieces):
    model, tokenizer, objective, cfg = pieces
    trainer = ESTrainer(model, tokenizer, objective, cfg)
    original = trainer.theta.clone()

    perturbed = original + 0.1
    trainer._set_theta(perturbed)
    from torch.nn.utils import parameters_to_vector

    readback = parameters_to_vector(trainer.params).detach()
    torch.testing.assert_close(readback, perturbed)

    trainer._set_theta(original)


def test_objective_is_deterministic_at_fixed_theta(pieces):
    model, tokenizer, objective, cfg = pieces
    trainer = ESTrainer(model, tokenizer, objective, cfg)
    first = trainer._objective_fn(trainer.theta)
    second = trainer._objective_fn(trainer.theta)
    assert first == pytest.approx(second)


def test_objective_responds_to_theta(pieces):
    model, tokenizer, objective, cfg = pieces
    trainer = ESTrainer(model, tokenizer, objective, cfg)
    base_theta = trainer.theta.clone()

    outputs_before = objective._generate()
    trainer._set_theta(base_theta + 5.0)
    outputs_after = objective._generate()
    trainer._set_theta(base_theta)

    assert outputs_before != outputs_after, (
        "generation did not change under a large theta perturbation; the LoRA target "
        "modules probably matched nothing"
    )


def test_train_loop_runs_and_writes_history(pieces, tmp_path):
    model, tokenizer, objective, cfg = pieces
    cfg_local = ESConfig(**{**cfg.__dict__, "output_dir": str(tmp_path / "run")})
    trainer = ESTrainer(model, tokenizer, objective, cfg_local)
    history = trainer.train()

    assert len(history) == cfg_local.num_es_steps + 1
    history_fp = os.path.join(cfg_local.output_dir, "es_history.jsonl")
    assert os.path.exists(history_fp)
    rows = [json.loads(line) for line in open(history_fp, encoding="utf-8")]
    assert rows[0]["initial"] is True
    assert all("step" in r for r in rows)
    assert all(r["num_evaluations"] == 4 for r in rows if "num_evaluations" in r)


def test_saved_model_is_loadable_by_automodel(pieces, tmp_path):
    model, tokenizer, objective, cfg = pieces
    out = str(tmp_path / "saved")
    cfg_local = ESConfig(**{**cfg.__dict__, "output_dir": out})
    trainer = ESTrainer(model, tokenizer, objective, cfg_local)
    trainer.save_model(out)

    assert os.path.exists(os.path.join(out, "config.json"))
    reloaded = AutoModelForCausalLM.from_pretrained(out)
    assert reloaded is not None
    assert not any("lora" in n.lower() for n, _ in reloaded.named_parameters())


def test_tracker_sees_real_ehrlich_scores_through_the_objective(pieces):
    model, tokenizer, objective, cfg = pieces
    tracker = ParticleTracker(objective.test_fn)
    obj = EhrlichGenerationObjective(
        model=model,
        tokenizer=tokenizer,
        test_fn=objective.test_fn,
        seed_particles=objective.seed_particles,
        seed_scores=objective.seed_scores,
        cfg=cfg,
        tracker=tracker,
    )

    fake = [
        json.dumps([0] * EHRLICH_DIM),
        json.dumps([0] * EHRLICH_DIM),
        json.dumps([1, 2, 3, 4, 5, 6, 7, 0]),
        "not a particle at all",
    ]
    obj._generate = lambda: fake  # noqa: E731 -- deliberate substitution

    tracker.begin_step()
    value, metrics = obj()

    assert math.isfinite(value)
    assert tracker.total_generated == 4
    assert tracker.num_parsable == 3
    assert len(tracker.cache) == 2, "the duplicate must not create a second cache entry"
    assert tracker.oracle_calls == 2

    snap = tracker.snapshot()
    assert snap["step_pct_parsable"] == pytest.approx(0.75)
    assert snap["step_pct_unique"] == pytest.approx(0.5)
    assert 0.0 <= snap["best_regret_so_far"] <= 1.0


def test_regret_matches_oracle_on_real_ehrlich(pieces):
    _, _, objective, _ = pieces
    fn = objective.test_fn
    particle = [0] * EHRLICH_DIM
    score = float(fn(torch.LongTensor([particle])).item())
    regret = regret_from_score(score)
    if math.isinf(score):
        assert regret == pytest.approx(1.0)
    else:
        assert 0.0 <= regret <= 1.0
        assert regret == pytest.approx(1.0 + score)


def test_history_carries_cumulative_tracking(pieces, tmp_path):
    model, tokenizer, objective, cfg = pieces
    tracker = ParticleTracker(objective.test_fn)
    obj = EhrlichGenerationObjective(
        model=model, tokenizer=tokenizer, test_fn=objective.test_fn,
        seed_particles=objective.seed_particles, seed_scores=objective.seed_scores,
        cfg=cfg, tracker=tracker,
    )
    cfg_local = ESConfig(**{**cfg.__dict__, "output_dir": str(tmp_path / "tracked")})
    trainer = ESTrainer(model, tokenizer, obj, cfg_local)
    trainer.train()

    rows = [
        json.loads(line)
        for line in open(
            os.path.join(cfg_local.output_dir, "es_history.jsonl"), encoding="utf-8"
        )
    ]
    stepped = [r for r in rows if r.get("step", 0) > 0]
    required = {"cum_oracle_calls", "cum_generated", "cum_unique",
                "best_regret_so_far", "step_pct_unique", "step_pct_parsable"}
    for r in stepped:
        assert required <= set(r), required - set(r)
    gens = [r["cum_generated"] for r in stepped]
    assert all(b >= a for a, b in zip(gens, gens[1:])), gens
    assert os.path.exists(
        os.path.join(cfg_local.output_dir, "es_scored_particles.jsonl")
    )


def test_learned_sigma_changes_during_a_real_run(pieces, tmp_path):
    model, tokenizer, objective, cfg = pieces
    cfg_local = ESConfig(
        **{
            **cfg.__dict__,
            "output_dir": str(tmp_path / "sigma"),
            "learn_sigma": True,
            "lr_sigma": 0.2,
            "num_es_steps": 2,
        }
    )
    trainer = ESTrainer(model, tokenizer, objective, cfg_local)
    initial_sigma = trainer.sigma.clone()
    trainer.train()
    assert not torch.allclose(trainer.sigma, initial_sigma), (
        "sigma never moved; the learned-distribution update is not firing"
    )
