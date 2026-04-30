# Submissions

Drop your `holdout_decisions.csv` here.

**Required columns:** `account_id`, `decision_idx`, `action`.
**Optional:** `propensity`, `reason_codes`.

Match the `(account_id, decision_idx)` pairs in
`eval/holdout_accounts.parquet`. Missing rows = `no_op` for grading.
