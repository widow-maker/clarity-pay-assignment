"""Tiny FastAPI stub for the online-API stretch goal.

The candidate's online policy can POST decisions here. The stub:
  - validates the payload against a contract
  - assigns a server-side decision_id
  - returns a synthetic logged outcome (so the candidate can demo a feedback loop)

Run:
    uv run uvicorn mock-decision-log.main:app --reload --port 8001
"""

from __future__ import annotations

import time
import uuid
from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

ACTIONS = {"no_op", "auto_reminder", "human_call", "payment_plan", "settle_50pct"}

app = FastAPI(title="ClarityPay Mock Decision Log", version="0.1.0")


class DecisionIn(BaseModel):
    account_id: str
    decision_idx: int = Field(..., ge=0)
    action: str
    propensity: float | None = Field(default=None, ge=0.0, le=1.0)
    reason_codes: list[str] = Field(default_factory=list)
    model_version: str | None = None

    @field_validator("action")
    @classmethod
    def _valid_action(cls, v: str) -> str:
        if v not in ACTIONS:
            raise ValueError(f"action must be one of {sorted(ACTIONS)}")
        return v


class DecisionOut(BaseModel):
    decision_id: str
    logged_at_utc: str
    echo_action: str
    synthetic_outcome_30d_usd: float
    note: str = "Synthetic outcome — for candidate demo only."


@app.post("/decide", response_model=DecisionOut)
def decide(decision: DecisionIn) -> DecisionOut:
    if not decision.account_id:
        raise HTTPException(status_code=400, detail="account_id required")
    return DecisionOut(
        decision_id=str(uuid.uuid4()),
        logged_at_utc=datetime.now(timezone.utc).isoformat(),
        echo_action=decision.action,
        synthetic_outcome_30d_usd=round(50.0 + (hash(decision.account_id) % 200), 2),
    )


@app.get("/healthz")
def healthz() -> dict:
    return {"ok": True, "ts": time.time()}
