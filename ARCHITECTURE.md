# Production Architecture - Collections NBA

Initial draft. Vendor-agnostic. Five planes - data, decision, ML, governance, operational - plus a scaling section.

Shipped policy: `ThresholdQHatPolicy(call ≥ 15, auto ≥ 5, plan ≥ 10, settle ≥ 10 USD)` on a cross-fit IPS-weighted `HistGradientBoostingRegressor` (Q̂). All four `action_menu.json` constraints (no-contact, DPD ≥ 30 for settle, FDCPA window, frequency caps) enforced in `policy/constraints.py` and re-enforced at the eligibility service.

---

## System diagram

```mermaid
flowchart TB
    subgraph DATA [Data plane]
        SRC[(Servicing DB +<br/>workflow events)]
        WH[(Warehouse<br/>decisions + outcomes<br/>joined after 30d)]
        STORE[(Feature store)]
    end

    subgraph DECIDE [Decision plane]
        ORCH[Orchestrator]
        ELIG[Eligibility<br/>no_contact · DPD ·<br/>FDCPA · freq caps]
        SPLIT{Traffic split<br/>sticky by<br/>account_id}
        POL[POST /decide<br/>champion]
        CHAL[POST /decide<br/>challenger]
        SHADOW[Shadow scorer<br/>never serves]
        LOG[(Decision log<br/>arm + model_version)]
    end

    subgraph ML [ML plane]
        TRAIN_POL[Policy Q̂ retrain<br/>monthly]
        TRAIN_OPE[OPE Q̂ refit<br/>daily]
        EVAL[Daily OPE +<br/>per-arm direct<br/>measurement]
        REG[(Registry<br/>champion · challenger ·<br/>shadow · replay)]
    end

    subgraph OPSGOV [Governance + Ops]
        GUARD[Hard guardrails]
        DASH[Grafana +<br/>Pagerduty]
    end

    %% ── DATA flow (blue) ──
    SRC --> WH
    WH --> STORE
    LOG --> WH
    POL --> LOG
    CHAL --> LOG
    SHADOW --> LOG

    %% ── TRAINING flow (purple) ──
    WH --> TRAIN_POL
    WH --> TRAIN_OPE
    WH --> EVAL
    TRAIN_POL --> REG
    TRAIN_OPE --> EVAL
    EVAL -->|promotion gate +<br/>A/B stopping rule| REG

    %% ── SERVING + A/B flow (green) ──
    ORCH --> ELIG
    ELIG --> SPLIT
    SPLIT -->|champion arm| POL
    SPLIT -->|challenger arm| CHAL
    ELIG --> SHADOW
    REG --> POL
    REG --> CHAL
    REG --> SHADOW
    STORE --> POL
    STORE --> CHAL
    STORE --> SHADOW

    %% ── GOVERNANCE + MONITORING (orange) ──
    GUARD --> ELIG
    EVAL --> DASH

    %% ── Edge coloring by flow type ──
    linkStyle 0,1,2,3,4,5 stroke:#4a90e2,stroke-width:2.5px
    linkStyle 6,7,8,9,10,11 stroke:#a679c4,stroke-width:2.5px
    linkStyle 12,13,14,15,16,17,18,19,20,21,22 stroke:#52b788,stroke-width:2.5px
    linkStyle 23,24 stroke:#e8a04f,stroke-width:2.5px

    %% ── Node coloring ──
    classDef store fill:#1e3a5f,stroke:#4a90e2,color:#fff
    classDef proc fill:#2a2a2a,stroke:#888,color:#fff
    classDef decision fill:#3a3022,stroke:#e8a04f,color:#fff

    class SRC,WH,STORE,LOG,REG store
    class ORCH,ELIG,POL,CHAL,SHADOW,TRAIN_POL,TRAIN_OPE,EVAL,DASH,GUARD proc
    class SPLIT decision
```

**Flow legend** (edges are colored by what's moving):
- **Blue - data flow.** Raw events → warehouse → feature store; decision log → warehouse (via the 30-day outcome join).
- **Purple - training flow.** Warehouse → training jobs → registry / evaluator.
- **Green - serving + A/B flow.** Orchestrator → eligibility → traffic split → champion / challenger / shadow; registry + feature store → the three policy nodes.
- **Orange - governance + monitoring flow.** Guardrails into eligibility; evaluator into dashboards.

---

## 1. Data plane

**Sources.** Loan / servicing core, customer master, collections workflow events (calls, SMSes, payments, settlements). The action and outcome columns the decision plane writes back close the feedback loop.

**Landing.** Nightly CDC into a lake (Iceberg / Delta) as conformed parquet. Nightly is the right cadence for daily decisioning.

**Warehouse.** Two tables:

| Table | One row per | Holds |
|---|---|---|
| `account_decisions` | `(account_id, decision_idx)` | Features at decision time, action, propensity, `decision_id`, `model_version` |
| `action_outcomes_30d` | `decision_id` | Joined 30 days later: `gross_recovery_30d_usd`, `action_cost_usd`, `net_recovery_30d_usd` |

Two tables instead of one denormalised one because decisions exist *now* and outcomes exist 30 days *later* - separating them makes the structural lag visible to anyone reading the schema.

**Feature store.** One store, used by both training (point-in-time historical lookups) and serving (low-latency reads at `/decide`). Same transform code writes everything, so training-time and serving-time features can't diverge.

**Point-in-time correctness.** For any historical `(account, timestamp)`, the store must return features observable *at that time* - never future information. This is the single most common production-ML bug; test fixtures verify it explicitly.

---

## 2. Decision plane

**Orchestrator.** Daily batch. Walks delinquent accounts; for each, calls eligibility → policy → log. Stateless.

**Eligibility service.** The four menu constraints, checked before the policy runs. Some need request-time context the policy doesn't see (current local hour for FDCPA, rolling-window timestamps for frequency caps), which is why this layer exists. Same `policy/constraints.py` code runs in both the policy and the eligibility service - they can't disagree.

Why constraints are enforced in both layers:
- **In the policy** so offline OPE evaluations respect the rules. Without this, offline-vs-online numbers diverge silently.
- **At eligibility** so a buggy or rolled-back policy still can't violate regulation. Independent of the model.

**Online inference (`POST /decide`).** Stateless. Contract matches `mock-decision-log/main.py`:

```
Request:  account_id, decision_idx, feasible_action_set, model_version
Response: action, propensity, reason_codes, decision_id, model_version
```

Latency: feature lookup ~5-20 ms (dominant), Q̂ inference < 1 ms, p99 SLO 50 ms. CPU-only - HistGBM doesn't need GPU.

**Decision log.** Append-only, every decision (champion / challenger / shadow). Schema: features snapshot + feasible set + action + propensity + reason codes + `model_version` + `arm`. Streams to warehouse via Kafka; retained 7 years.

One table doing three jobs: training input, audit trail, rollback safety net.

**Feedback collection.** Outcomes land 30 days after the decision via standard servicing ETL, joined on `decision_id`. The 30-day wait is structural - it's the only ground-truth signal, paces everything else in the architecture.

---

## 3. ML plane

### Two Q̂s, two cadences

Same code (`eval/reward_model.py:CrossFitRewardModel`), different jobs:

| Q̂ | Used by | Cadence | Window |
|---|---|---|---|
| **Policy Q̂** | `ThresholdQHatPolicy` in production | Monthly | 12 months |
| **OPE Q̂** | DR / SWITCH-DR control variate in daily eval | Daily | 90 days |

**Policy Q̂ = actuator.** Each promotion has a 30-day shadow gate. Daily retrains would just queue candidates that never deploy. Monthly keeps the deploy pipeline coherent.

**OPE Q̂ = sensor.** Never serves a decision; only tightens DR's CI. Fresher → sharper. No reason to delay.

### Continuous eval loop (daily)

```
1. Refit OPE Q̂ on rolling 90-day window
2. Pull yesterday's decisions joined with outcomes from 30d prior

OPE track (always on):
3a. Run evaluator on every active model (champion, shadow if any, challenger if A/B live):
      DR primary, SWITCH-DR auto-switched at ESS_frac < 20%,
      cluster-bootstrap CIs by account_id, per-segment lift

Direct-measurement track (only when A/B is live):
3b. For each arm, account_id-clustered bootstrap mean of net_recovery_30d_usd
    on that arm's matured-outcomes slice

4. Write to dashboards + gating cache:
     shadow gate: 30-day rolling OPE comparison vs champion
     A/B stopping rule: per-arm direct-measurement CI vs champion
```

### Registry

Four slots - **champion** (serves), **challenger** (serves during A/B), **shadow** (scores every request, never serves), **logged_replay_v0** (rollback target, always present). Each artifact carries training window + diagnostic JSON + commit hash. Models immutable; previous champions retained for rollback.

### Three gates: shadow → A/B → full rollout

**Shadow.** New candidate enters shadow slot. Scores every request; logged but not served. Promotes to challenger after 30 consecutive days of shadow OPE ≥ champion OPE on the primary estimator. Why 30 days: the outcome maturation window.

**A/B ramp.** Traffic splitter routes a fraction of accounts to the challenger. Sticky by `account_id` hash - once in challenger arm, stays there for the test, otherwise per-account action sequences mix across policies and break both per-account dynamics and the cluster bootstrap. Ramp 10% → 50% → 100%, each step gated on per-arm direct-measurement CI excluding zero downside vs champion at the power-calc'd N. Sequential stopping rule (Bayesian posterior on lift, or O'Brien-Fleming if frequentist): roll back if CI excludes positive lift, advance if it excludes downside, continue if inconclusive.

**Full rollout.** Challenger → champion. Old champion retired (not overwritten).

Shadow before A/B, not in parallel, so the A/B blast radius is small - by the time we ramp to 10%, we already have 30 days of OPE evidence the candidate isn't a regression.

### Drift monitors

| Signal | Metric | Threshold | Response |
|---|---|---|---|
| Feature drift | KL per feature vs training distribution | > 0.3 for 3 days | investigate; > 0.5 → block next promotion |
| Action drift | KL of action distribution vs last-retrain baseline | > 0.3 | page on-call |
| Reward drift | rolling 7-day mean `net_recovery` vs baseline | drop > 10 USD / decision | halt rollout |
| ESS | daily ESS_frac on active policy | < 2% | review; < 1% → halt |

Thresholds tunable - they need a quarter of production noise to be calibrated properly.

---

## 4. Governance plane

**Hard guardrails.** The four menu constraints checked at the eligibility layer, independent of the model. A violation is a P1 - halts the policy service via rollback.

**Reason codes.** First-class column in the decision log:

```
picked=human_call | score=189.02 | runner_up=payment_plan;margin=51.85 |
constraints[dpd=12<30 -> settle_50pct blocked]
```

Three non-negotiables: action picked, runner-up + margin, binding constraints. Answers the auditor's *"why did we call this account on day 14?"* without re-running the model.

**Audit trail.** The decision log *is* the audit trail - same table, different query. No separate datastore to keep in sync. Retained 7 years (collections regulatory floor).

**Model review.** Quarterly board: ML, risk, legal, ops. Owns champion promotion, retraining authorisation, sunset decisions, fairness audit results.

---

## 5. Operational plane

**Orchestration.** Airflow / Argo for batch (daily eval, daily OPE Q̂ refit, monthly retrain). Decision-plane orchestrator runs on *separate* compute - a training crash should never take the decision service down.

**Dashboards (Grafana).** Refreshed every 5 min. Every panel breaks down by `arm` so A/B is observable in real time:

1. **OPE estimates trend** - DR · SWITCH-DR · SNIPS with CIs, per arm. Logged-policy mean as reference.
2. **Per-segment lift** - primary estimator × segment × week × arm.
3. **Action mix** - daily distribution + KL vs baseline, per segment and per arm.
4. **ESS / weight stats** - daily ESS_frac, max weight, clip fraction, per arm.
5. **Guardrail health** - attempted violations (target 0); p99 latency + uptime.
6. **A/B per-arm direct measurement** (only when A/B is live) - per-arm `net_recovery_30d_usd` with CIs + sequential-test status. The model-review-board panel during a ramp.

**Alerting.**

| Alert | Severity | Action |
|---|---|---|
| Guardrail violation > 0 | P1 | halt service, page on-call |
| Feature / action KL > 0.3 for 3 days | P2 | page within 1 h |
| 7-day rolling DR drops > 10 USD | P2 | page within 1 h |
| ESS_frac < 2% | P2 | page within 1 h |
| Policy service p99 > 100 ms | P3 | scale horizontally |

**On-call.** Paired rotation: ML on-call + servicing-ops on-call. P1s usually need both - model fix and ops fix together. Runbook = §6.

---

## 6. Scaling

### Today (1× - ~200 decisions / day, ~50k / year)

Single-machine everything. One process for training, one for daily OPE, one feature store, no sharding, no parallelism. The 12-month warehouse fits in memory (under 100 MB of `account_decisions` + `action_outcomes_30d`); the 49-column feature matrix at 50k rows is trivial. p99 of `/decide` is set by feature-store lookup (5-20 ms), nothing else moves.

The conceptual architecture in the diagram doesn't change at any scale - what changes is the implementation of each box. The sections below trace what fails first as volume grows, why, and what we'd swap in.

### 10× (~2k / day)

Nothing structural changes. Single-machine everything still works. Daily OPE takes ~15 minutes instead of ~75 seconds; monthly retrain takes a minute. Feature-store reads top out around 1 read/sec at peak - well under any KV store's headroom. The only thing worth doing is partitioning the decision-log Kafka topic by `account_id` so downstream consumers (warehouse sink, drift monitor) can parallelise consumption, but that's a hygiene improvement, not a forced move.

### 100× (~20k / day, ~7M / year)

The first real bottleneck is **feature-store read throughput at peak decisioning**. If the orchestrator pushes 20k decisions through in a 2-hour window, that's ~3 reads/sec sustained - still fine for any modern KV store, but worth pre-warming caches and making sure the online store is sized for burst, not average. Mitigation: shard the feature store by `account_id` hash so reads parallelise naturally.

The **OPE Q̂ refit** starts to take ~30 minutes on the 90-day rolling window. Still fits in a daily job, but the window starts dominating the daily cron schedule. Move from single-process Python to a small spark-on-pandas (or polars) implementation; CrossFitRewardModel.fit stays the same, only the data loading changes.

**Cluster-bootstrap CIs** at 1000 reps × 7M decisions × 5 estimators is the second pinch point. Bootstrap is embarrassingly parallel - fork to N workers, each resamples accounts independently, aggregate at the end. Linear speedup until you hit memory pressure on the resampled slice.

**Warehouse storage** at 7M decisions × 49 columns × 7-year retention is roughly 10 GB of hot data plus 60 GB cold. Trivial - single Iceberg/Delta table with partitioning by month is enough.

### 1000× (~200k / day, ~70M / year)

This is where the architecture stops being "scale it up" and becomes "scale it out."

**Decision plane.** `/decide` needs to be horizontally scaled - multiple stateless instances behind a load balancer. Sticky-by-account_id routing (so A/B-arm membership is stable per account) becomes a router concern, not a single-process concern. The traffic splitter's hash function and per-account-arm mapping must be deterministic and consistent across all `/decide` instances. The decision-log Kafka topic needs partition count = number of `/decide` workers, with `account_id` as the partition key so write ordering per account is preserved.

**Feature store.** Now serving real load - 200k reads / hour peak, 50+ reads/sec sustained. At this point the offline/online distinction we've been deferring becomes load-bearing: a hot online store (Redis, DynamoDB, or similar) keyed by `account_id` for serving, plus the offline warehouse for training. The single rule from earlier (same transform code writes both) gets enforced via a shared library so the two stores can't drift.

**Training.** HistGBM on 70M rows still fits in a beefy single machine (high-RAM instance, maybe 256-512 GB) but the line is in sight. Two responses:
- (a) **stick with single-machine** but use down-sampling for the cross-fitting (subsample per fold to a tractable size with IPS-correction in the weights);
- (b) **distribute** via LightGBM/XGBoost-on-Spark with HistGBM-compatible defaults.

Pick (a) first - it preserves the exact estimator and the IPS weighting is well-defined under subsampling. Move to (b) only when (a) starts showing variance issues.

**Daily OPE.** Becomes a Spark job rather than a single-process Python run. The estimator math (DR, SWITCH-DR) is row-wise so it vectorizes naturally; the cluster bootstrap parallelizes across the 1000 reps. Expect job runtime to hold under 4 hours on a small Spark cluster (~20 executors).

**Decision-log storage.** 70M rows/year × 49 columns × 7-year retention is ~250 GB hot, ~1.5 TB cold. Move to columnar storage (Parquet/ORC) partitioned by month; cold partitions tier to object storage. Annual storage cost in low-thousands USD on AWS at this scale - not a forcing function.

### Beyond raw volume - three concerns that scale differently

These aren't proportional to decisions/day. They scale with the *shape* of the data or the *organisational* footprint.

**1. Per-segment coverage.** Doubling traffic doesn't help if the new traffic concentrates in segments we already have rich coverage on. A thin segment with persistently low ESS (say, `thin_file` accounts under our current logged policy) can't be safely served by the candidate regardless of overall log size - the OPE numbers there will have wide CIs that never tighten just because the global N grew. Responses, in order of cost:
- **Explore more on the thin segment** - bump exploration ε on those accounts so the propensity floor stays well above the importance-weight clip (the OPE estimator can only trust what it has support for).
- **Stratified bootstrap** - resample within segments rather than globally, so per-segment CIs reflect per-segment sample size honestly.
- **Per-segment Q̂s** - train a separate model per under-covered segment. Last resort; adds operational complexity and only pays off when a segment has both low ESS *and* qualitatively different reward dynamics.

**2. Multi-portfolio.** If ClarityPay rolls this out to auto-loan delinquencies on top of BNPL, the architecture stays the same but the model namespacing matters. Two paths:
- **One Q̂ per portfolio** - simplest. Each portfolio has its own training pipeline, its own champion, its own registry slot, its own dashboards. Independent failure modes.
- **One Q̂ with a portfolio feature** - more sample-efficient if portfolios share dynamics, but couples the deploy cadence across portfolios (one P1 in auto loans halts BNPL too).

Start with one-Q̂-per-portfolio. The cross-portfolio version is an optimisation once we have evidence the portfolios actually share signal.

**3. Multi-region.** US-only today; if ClarityPay expands internationally, FDCPA stops being the only regulatory frame. The eligibility service becomes region-aware (different call-window rules, different no-contact semantics, possibly GDPR for the EU). The architectural change is small - eligibility takes a region code, looks up the right rule pack - but the *operational* footprint multiplies. Each region needs its own data residency, its own audit trail, its own on-call coverage.

### What never changes

The shape of the loop. The single-source-of-truth invariants (one constraint library, one feature-transform library, one decision log). The promotion gates (shadow → A/B → full). Even at 1000× volume across three portfolios and two regions, the conceptual diagram is the same - the boxes just get fatter (sharded, distributed, multi-region) without new boxes appearing. That stability of the abstraction is the main reason to invest in getting it right at 1×.
