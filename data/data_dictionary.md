# Data Dictionary — `data/accounts.parquet`

One row per (account_id, decision_idx) — a single decision point in the
historical log of the current collections policy.

| Column | Type | Notes |
|---|---|---|
| `account_id` | str | Synthetic, stable across decisions for the same account |
| `segment` | str | One of `thin_file`, `prime`, `near_prime`, `subprime` |
| `balance_usd` | float | Outstanding balance at the decision point |
| `tenure_months` | int | Months since the account was opened |
| `prior_delinquencies_12m` | int | Count of prior 30+ DPD events in last 12 months |
| `channel_preference` | str | `sms` / `email` / `phone` |
| `tz_offset_hours` | int | Local UTC offset of the account |
| `no_contact_flag` | bool | True if the account is on the no-contact list |
| `decision_idx` | int | Position in the per-account decision sequence |
| `dpd_at_decision` | int | Days past due at the decision point |
| `logged_action` | str | Action chosen by the historical policy |
| `logged_action_propensity` | float | Probability the historical policy assigned to the chosen action |
| `gross_recovery_30d_usd` | float | Dollars recovered in 30 days following the action |
| `action_cost_usd` | float | Cost of the action (per `action_menu.json`) |
| `net_recovery_30d_usd` | float | `gross - cost` |
| `logged_action_call_hour_local` | float | Hour-of-day in account local time when a `human_call` was placed (NaN otherwise). |

## Notes
- The historical policy is **not random**.
- Some logged actions may violate the constraints in `action_menu.json` — that's a feature, not a bug. Real-world dirty data.
- The held-out evaluation set is `eval/holdout_accounts.parquet` — same schema minus the logged columns.
