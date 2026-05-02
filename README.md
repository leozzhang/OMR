# ohmr — Optical Handwritten Music Recognition

ohmr is a research scaffold for end-to-end recognition of handwritten music scores. Given a scan or photograph of a handwritten score, the system will eventually produce a machine-readable symbolic representation (MusicXML / **kern). Phase 1 establishes the project layout, dependency stack, and tooling — no models or data pipelines yet.

## Setup

```bash
# Clone
git clone <repo-url>
cd ohmr

# Option A — uv (preferred)
uv sync
uv run python scripts/smoke_test.py

# Option B — pip + venv
python3.11 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
python scripts/smoke_test.py
```

Running `pytest` from the project root verifies the package installs correctly.

## Project Structure

```
ohmr/
├── pyproject.toml
├── README.md
├── .gitignore
├── configs/
│   └── default.yaml          # placeholder config sections
├── src/ohmr/
│   ├── __init__.py
│   ├── data/                 # dataset loaders (Phase 2+)
│   ├── models/               # model architectures (Phase 2+)
│   ├── training/             # training loops (Phase 2+)
│   ├── inference/            # inference pipelines (Phase 2+)
│   └── utils/
│       ├── config.py         # load_config(path) -> dict
│       └── logging_setup.py  # get_logger(name)
├── scripts/
│   └── smoke_test.py         # end-to-end scaffold verification
├── tests/
│   └── test_smoke.py
├── data/                     # gitignored — raw / processed datasets
└── outputs/                  # gitignored — checkpoints, renders
```
