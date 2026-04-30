# Sr MLE Take-Home — Collections Next-Best-Action

Welcome. Read [`INSTRUCTIONS.md`](./INSTRUCTIONS.md) first. Everything you need
is in this repo.

## Quickstart

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt   # if you choose to, or use your own toolchain
python -c "import pandas as pd; print(pd.read_parquet('data/accounts.parquet').head())"
```

You can use any Python toolchain you like. We use `uv` internally; it is not required.

## What's in here

| Path | What |
|---|---|
| `INSTRUCTIONS.md` | The brief, the rubric, and what we expect you to ship |
| `data/accounts.parquet` | ~50k logged collections decisions with features, actions, outcomes |
| `data/action_menu.json` | The five actions, their costs, and regulatory constraints |
| `data/data_dictionary.md` | Schema reference |
| `eval/holdout_accounts.parquet` | Unlabeled holdout. Submit your decisions here. |
| `mock-decision-log/` | Optional: a tiny FastAPI service for the online stretch goal |
| `submissions/` | Drop your `holdout_decisions.csv` here |

## What we want back

A single PR or zip with at minimum: `policy/`, `eval/`, `REPORT.md`,
`ARCHITECTURE.md`, `tests/`, `AI_USAGE.md`, and `submissions/holdout_decisions.csv`.

Optional stretch deliverables are listed in `INSTRUCTIONS.md`.

## Ground rules

- ~8 hours of focused work. We don't reward people for going over.
- AI tools are explicitly allowed. You will be asked about your usage in the live walkthrough.
- Clean Python is fine. Ship something that runs.
- If something is unclear, write your assumption in `REPORT.md` and proceed.
