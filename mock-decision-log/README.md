# Mock Decision Log

Tiny FastAPI stub for the *online API* stretch goal in `INSTRUCTIONS.md`.

```bash
uv pip install fastapi uvicorn pydantic
uv run uvicorn mock-decision-log.main:app --reload --port 8001
```

`POST /decide` accepts:

```json
{
  "account_id": "A000123",
  "decision_idx": 0,
  "action": "auto_reminder",
  "propensity": 0.42,
  "reason_codes": ["dpd<7", "channel_pref=sms"],
  "model_version": "v0.1"
}
```

Returns a synthetic logged outcome so you can demo a feedback loop.
