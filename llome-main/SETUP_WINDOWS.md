# Local Windows setup (CPU only)

- Venv: `C:\Users\LHe\venvs\llome` (Python 3.10, uv-managed — separate from the system Python312).
  Kept outside OneDrive so the ~2 GB of torch files don't sync.
- Deps: `requirements-windows-cpu.txt` = `requirements.txt` minus the Linux-only
  `nvidia-*-cu12` and `triton` pins. Torch is 2.3.1+cpu.

Rebuild:
```
uv venv --python 3.10 C:\Users\LHe\venvs\llome
set VIRTUAL_ENV=C:\Users\LHe\venvs\llome
uv pip install -r requirements-windows-cpu.txt
```

Use:
```
C:\Users\LHe\venvs\llome\Scripts\activate
python -m pytest -q
python -m synthetic_dataset_generator output_dir=C:/temp/llome_out wandb_mode=disabled num_opt_steps=10
```

Limits on this machine:
- `run_pipeline.py` submits every stage via `sbatch` through `/bin/bash` — needs a Linux SLURM cluster.
- SFT / DPO / MargE training and generation (pythia-2.8b) need CUDA GPUs; `model_client_test` skips without one.
- CPU-only pieces that work here: GA seed generation (`synthetic_dataset_generator`),
  dataset formatting (`synthetic_dataset_formatter`), Ehrlich test functions, unit tests.
