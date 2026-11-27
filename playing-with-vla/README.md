# Playing with VLA: from paper to code

Readable, step-by-step implementations of the **π₀** and **π₀.₅** vision-language-action
policies, rebuilt from the papers ([π₀](https://arxiv.org/abs/2410.24164),
[π₀.₅](https://arxiv.org/abs/2504.16054)) and
[OpenPI](https://github.com/Physical-Intelligence/openpi/tree/main). Every module
(SigLIP vision encoder, two-expert transformer, flow-matching loss, training loop,
action sampling, checkpoints) is written out and explained.

**Read the lessons online:** https://sorobedio.github.io/learning/vla/index.html

## Notebooks

| Lesson | JAX / Flax NNX | PyTorch / TorchTPU |
|---|---|---|
| π₀ | [pi0_nnx.ipynb](srcs/notebooks/pi0_nnx.ipynb) · [.py](srcs/notebooks/pi0_nnx.py) | [pi0_torch.ipynb](srcs/notebooks/pi0_torch.ipynb) · [.py](srcs/notebooks/pi0_torch.py) |
| π₀.₅ | [pi05_nnx.ipynb](srcs/notebooks/pi05_nnx.ipynb) · [.py](srcs/notebooks/pi05_nnx.py) | [pi05_torch.ipynb](srcs/notebooks/pi05_torch.ipynb) · [.py](srcs/notebooks/pi05_torch.py) |

Start with π₀, then read π₀.₅ for what changes. The `.py` files are Jupytext
(percent-format) copies of the notebooks and run as plain scripts.

## Layout

```text
playing-with-vla/
├── srcs/
│   ├── notebooks/   # executed .ipynb, Jupytext .py, SVG figures
│   ├── pi0/         # π₀: config, data contract, jax/ and torch/ modules, train, run
│   └── pi05/        # π₀.₅ additions (adaptive norm, state tokens): jax/ and torch/
├── tests/           # numerical tests, incl. comparison against a bundled OpenPI snapshot
├── tools/           # notebook and figure generators
├── docs/            # validation reports (NNX, PyTorch, π₀.₅)
└── requirements-*.txt
```

## Run

Python 3.12+. Small configs and synthetic inputs, so everything runs on CPU.

```bash
python -m venv .venv && source .venv/bin/activate

# JAX / Flax NNX
pip install -r requirements-nnx.txt
python srcs/notebooks/pi0_nnx.py
python -m srcs.pi0.jax.run --steps 10 --output outputs/pi0
python -m srcs.pi05.jax.run --steps 10

# PyTorch (CPU/CUDA: requirements-torch.txt, TPU: requirements-torchtpu.txt)
pip install -r requirements-torch.txt
python srcs/notebooks/pi0_torch.py
python -m srcs.pi0.torch.run --device cpu --steps 10
PI0_DEVICE=tpu PI0_COMPILE=1 python srcs/notebooks/pi05_torch.py   # on a TPU host

# Tests
python -m pytest tests -q
```

This is a teaching implementation: the same computation as the full models at small
dimensions, not a pretrained robot policy. `Config()` gives the full ~3.3B
architecture, and `openpi_weights.py` maps OpenPI checkpoints onto these modules.
Real data can be supplied with `--data dataset.npz` (format in `srcs/pi0/data.py`).

## License

Apache 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE) for upstream attribution.
