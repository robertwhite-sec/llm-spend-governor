# llm-spend-governor

Per-vendor daily spend pacing for LLM applications.

`llm-spend-governor` is vendor-agnostic: a vendor is any string you configure.
It turns a vendor's remaining balance and renewal date into a daily budget, then
tracks spend against two percentages of that budget:

- a **soft limit** (warn) — default **80%**
- a **hard limit** (stop) — default **100%**

It keeps a tiny JSON state file with cross-process locking, supports a pluggable
alert hook, provides a `spend-governor status` CLI, and includes an optional
LiteLLM `CustomLogger` callback that records response cost and emits alerts.

## How pacing works

```
days_to_renewal = max(1, (renewal_date - today).days)
daily_budget    = remaining_balance / days_to_renewal
soft_limit      = daily_budget * soft_limit_pct / 100
hard_limit      = daily_budget * hard_limit_pct / 100
```

`remaining_balance` is the balance you configure; recording spend does **not**
change it. Refresh it with `configure_vendor(...)` when you sync the balance from
your provider. Spend and alert flags reset when the date changes.

When `today` is omitted, the current day is resolved after taking the state lock.
Day rollover only moves forward: a stale-day write (an explicit `today` earlier
than the stored day) raises `ConfigError` and never resets newer spend or alert
flags. A `status` query for an earlier date reports the stored newer day rather
than rolling state backward.

If `remaining_balance` is zero, today's budget and limits are zero, so the vendor
is immediately at its hard limit and is stopped.

Day boundaries use local time by default. Pass `tz="UTC"` (an IANA timezone
name) or a `tzinfo` to `SpendGovernor` to use that zone when `today` is not
given explicitly. An explicit `today` always wins.

## Overshoot and headroom

A hard limit is checked **before** a proxy call, not reserved for calls already in
flight. Many calls can pass the pre-check together and then all complete, taking
spend past the hard limit. The next pre-check then stops further calls.

Set `hard_limit_pct` below 100 for headroom, for example 90. Do not rely on the
hard limit as an exact cap on concurrent in-flight work; there is no cost
reservation at pre-call time in this version.

## Install

Python 3.11+ is required. Core has no third-party dependencies.

```bash
pip install .
```

Optional LiteLLM integration:

```bash
pip install ".[litellm]"
```

For development:

```bash
pip install -e ".[test]"
pytest -q
```

The real LiteLLM config-loader test needs `litellm[proxy]` (CI installs it);
without that extra it is skipped.

POSIX only: cross-process state locking uses `fcntl.flock`. On a platform
without `fcntl`, mutating operations fail closed with `StateError`.

## Quick start

`SpendGovernor()` uses the default state path:
`$SPEND_GOVERNOR_STATE` when set, otherwise
`$XDG_STATE_HOME/llm-spend-governor/state.json`, otherwise
`~/.local/state/llm-spend-governor/state.json`.

```python
from datetime import date, timedelta
from llm_spend_governor import SpendGovernor

governor = SpendGovernor()             # default XDG state path

governor.configure_vendor(
    "openai",
    remaining_balance="100",           # remaining balance for the vendor
    renewal_date=date.today() + timedelta(days=10),
    soft_limit_pct=80,                 # warn at 80% of today's budget
    hard_limit_pct=100,                # stop at 100% of today's budget
)

print(governor.status("openai").daily_budget)   # Decimal('10')

result = governor.record_spend("openai", "8.00")
print(result.status.label)                      # 'warn' (soft alert emitted)
print(result.alerts[0].kind)                    # 'soft'

result = governor.record_spend("openai", "2.00")
print(result.status.label)                      # 'stop'
print(result.blocked)                           # True
```

Call `assert_within_limit(...)` before a request if you want a hard-stop check
that raises `SpendLimitExceeded`:

```python
from llm_spend_governor import SpendLimitExceeded

try:
    governor.assert_within_limit("openai")
except SpendLimitExceeded as exc:
    print(exc.vendor, exc.status.spent_today, exc.status.hard_limit_amount)
```

## Vendor-agnostic examples

The vendor name is any non-empty string; these examples use generic names.

### Configure and inspect any vendor

```python
from datetime import date, timedelta
from llm_spend_governor import SpendGovernor

governor = SpendGovernor()
governor.configure_vendor(
    "provider-a",
    remaining_balance="50",
    renewal_date=date.today() + timedelta(days=10),
)
status = governor.status("provider-a")
print(status.vendor, status.daily_budget, status.label)
```

### Soft warning and hard stop

```python
from datetime import date, timedelta

governor = SpendGovernor()
governor.configure_vendor(
    "provider-b",
    remaining_balance="10",
    renewal_date=date.today() + timedelta(days=1),  # one day: budget = 10
    soft_limit_pct=60,            # warn at 6
    hard_limit_pct=90,            # stop at 9 (headroom below 100)
)
first = governor.record_spend("provider-b", "6")
second = governor.record_spend("provider-b", "3")
print(first.status.label, first.alerts[0].kind)   # warn soft
print(second.status.label, second.blocked)        # stop True
```

### Alert hook

```python
from datetime import date, timedelta
from llm_spend_governor import Alert, SpendGovernor

governor = SpendGovernor()

def notify(alert: Alert) -> None:
    print(f"[{alert.kind}] {alert.vendor}: {alert.message}")

governor.add_alert_hook(notify)
governor.configure_vendor(
    "provider-a", "10", date.today() + timedelta(days=1)
)
governor.record_spend("provider-a", "8")
```

Alert hooks receive an `Alert` and each threshold fires once per vendor per day.
Hooks are best-effort: an exception from a hook is logged and does not stop spend
accounting or other hooks.

### Day rollover

```python
from datetime import date, timedelta
from llm_spend_governor import SpendGovernor

governor = SpendGovernor()
day_one = date.today()
day_two = day_one + timedelta(days=1)
renewal = (day_one + timedelta(days=3)).isoformat()
governor.configure_vendor("provider-a", "10", renewal, today=day_one)
governor.record_spend("provider-a", "4", today=day_one)
print(governor.status("provider-a", today=day_two).spent_today)  # Decimal('0')
```

### Timezone boundary

```python
from datetime import date, timedelta
from llm_spend_governor import SpendGovernor

governor = SpendGovernor(tz="UTC")   # default is local time
governor.configure_vendor(
    "provider-a", "30", date.today() + timedelta(days=5)
)
print(governor.status("provider-a").day)   # today's date in UTC
```

## CLI

```bash
spend-governor status
spend-governor status --tz UTC
spend-governor status --today 2026-12-31
spend-governor status --json
spend-governor status --state /path/to/state.json
```

The default state path is `$SPEND_GOVERNOR_STATE` when set, otherwise
`$XDG_STATE_HOME/llm-spend-governor/state.json`, otherwise
`~/.local/state/llm-spend-governor/state.json`.

Example output:

```text
VENDOR     STATE  SPENT TODAY  DAILY BUDGET  % BUDGET  REMAINING  RENEWS      DAYS
---------  -----  -----------  ------------  --------  ---------  ----------  ----
anthropic  OK     1.00         4.55          22.0%     3.55       2027-01-01  11
openai     WARN   8.00         10.00         80.0%     2.00       2026-12-31  10
```

`--json` emits the same statuses as a JSON array with decimal values encoded as
strings. A missing state file shows `No vendors configured.` and exits 0. A corrupt
or unsupported state file, or an unknown `--tz`, prints an error and exits 1.

## LiteLLM integration

`SpendGovernorLogger` subclasses LiteLLM's public `CustomLogger` and implements
these public hooks:

- `async_pre_call_hook(user_api_key_dict, cache, data, call_type)` — **proxy
  only**. It raises `SpendLimitExceeded` when the vendor is already at or over
  its hard limit, blocking the next request.
- `log_success_event(kwargs, response_obj, start_time, end_time)` and
  `async_log_success_event(kwargs, response_obj, start_time, end_time)` — SDK
  and proxy request success hooks. They record response cost and emit alerts,
  including the hard-limit alert. They never block the finished call; under
  `fail_closed=True` they may raise an accounting error and LiteLLM logs it. In
  the proxy, the **next** pre-call is what blocks.

### LiteLLM SDK (`litellm.completion`)

The SDK does not call the proxy-only `async_pre_call_hook`. Check the limit
yourself before each call:

```python
from datetime import date, timedelta
from llm_spend_governor import SpendGovernor, SpendLimitExceeded

governor = SpendGovernor()
governor.configure_vendor(
    "openai", "100", date.today() + timedelta(days=10)
)

def call_model() -> object:
    governor.assert_within_limit("openai")  # raises at the hard limit
    return completion(model="openai/gpt-4o-mini", messages=[...])
```

To record cost automatically in the SDK, register the callback; raising in its
success hook is intentionally not used for blocking:

```python
import litellm
from llm_spend_governor.litellm import SpendGovernorLogger

litellm.callbacks = [SpendGovernorLogger(governor)]
```

Do not also call `governor.record_spend(...)` for the same response if the
callback is registered; that would count the cost twice. The callback records and
alerts; `assert_within_limit(...)` before each SDK call is the block path.

### LiteLLM proxy (`config.yaml`)

LiteLLM's callback loader takes a dotted path to an **instance**, not a class.
Register the package's module-level `proxy_handler_instance`:

```yaml
model_list:
  - model_name: gpt-4o-mini
    litellm_params:
      model: openai/gpt-4o-mini

litellm_settings:
  callbacks:
    - llm_spend_governor.litellm.proxy_handler_instance
```

A proxy exposes public model names (bare aliases such as `gpt-4o-mini`) before
routing, while the success payload can identify the resolved provider. Map every
public model group to one vendor so the pre-call and success hooks agree, and
configure that same vendor and state path before the proxy serves traffic. The
module-level instance reads:

- `SPEND_GOVERNOR_STATE` (shared state path, as elsewhere)
- `SPEND_GOVERNOR_VENDOR_MAP` (JSON object, e.g.
  `{"gpt-4o-mini": "openai"}`)
- `SPEND_GOVERNOR_FAIL_CLOSED` (`true`/`false`)

For example:

```bash
export SPEND_GOVERNOR_STATE=/var/lib/litellm/spend-state.json
export SPEND_GOVERNOR_VENDOR_MAP='{"gpt-4o-mini": "openai"}'
```

Every bare public model alias used in a proxy must appear in `vendor_map` (or
carry an explicit `custom_llm_provider`); an unmapped alias raises
`ConfigError` instead of falling back to `default`. To pass a `SpendGovernor`
object, a custom `vendor_map`, or `fail_closed=True` directly, construct an
instance in your own module next to `config.yaml` and point `callbacks` at that
module's instance, for example:

```python
# my_callbacks.py
from llm_spend_governor import SpendGovernor
from llm_spend_governor.litellm import SpendGovernorLogger

proxy_handler_instance = SpendGovernorLogger(
    SpendGovernor("/var/lib/litellm/spend-state.json"),
    vendor_map={"gpt-4o-mini": "openai"},
    fail_closed=True,
)
```

```yaml
litellm_settings:
  callbacks:
    - my_callbacks.proxy_handler_instance
```

Behaviour:

- Before a proxy call, `async_pre_call_hook` raises `SpendLimitExceeded` if the
  vendor is already at or over its hard limit. If the vendor is unknown it passes
  through by default; pass `fail_closed=True` to raise `UnknownVendorError`
  instead. With `fail_closed=True`, non-mapping request data raises
  `ConfigError`.
- After a successful call, `async_log_success_event` (or `log_success_event` for
  synchronous calls) records the response cost and emits soft/hard alerts. It
  does not raise at the hard limit. The next pre-call is blocked.
- Cost is read from `kwargs["response_cost"]`, with fallbacks to
  `litellm_params.response_cost`, `response_obj._hidden_params["response_cost"]`,
  `response_obj.response_cost`, and `response_obj.usage.total_cost`. For
  LiteLLM proxy/Router routing, the vendor is resolved first from
  `vendor_map` using `litellm_params.metadata.model_group` (or
  `model_group` / `standard_logging_object.model_group`) and only then from the
  request model/provider, so an alias whose deployment model/provider differs
  from the mapped vendor still accounts to the mapped vendor. Under
  `fail_closed=True`, a present but unmapped model group raises and latches.
  Without `fail_closed`, an unmapped model group (for example an alias that
  contains `/`) silently falls back to the request provider, so map every
  proxy `model_name` in `vendor_map`, or use `fail_closed=True`.
  A numeric
  zero is valid spend. Missing or unusable cost is treated as 0 when
  `fail_closed=False`; with `fail_closed=True` it raises
  `SpendAccountingError`, records no silent zero, and latches the failure in the
  shared state. Unknown vendors, malformed hook data, and state load/save/lock
  exceptions also raise explicitly and set that latch in `fail_closed=True` mode.
  Every proxy worker checks the shared latch before admitting a pre-call and
  raises `SpendAccountingError` until an operator explicitly clears it with
  `governor.clear_accounting_failure(expected_id)` (or
  `SpendGovernorLogger.clear_accounting_failure(expected_id)`), passing the
  required `id` reported by `accounting_failure()` or the raised
  `SpendLatchError`. There is no no-id clear. A wrong id changes neither the
  shared marker nor the local latch and returns `False`. If the marker cannot
  be written, read, or its storage cannot be verified, `fail_closed=True`
  raises `SpendLatchError` (a `SpendAccountingError` subclass) carrying the
  incident id, keeps an in-process latch so the local worker refuses even
  without a marker file, and every worker's pre-call fails closed when the
  shared latch storage cannot be trusted. On a marker-write failure the worker
  retries a few times immediately with short backoff, and again on its next
  record or pre-call, so other workers learn of the incident as soon as storage
  works again; the local latch itself clears only on a matching-id clear.

  `fail_closed=True` probes latch storage on each pre-call; put the state on
  local disk to avoid NFS latency. All workers must use the same `tz` and
  compatible clocks, because a backdated `record_spend` raises `ConfigError`.

  **Fail-closed guarantee and window.** With healthy shared storage, every
  proxy worker refuses pre-calls while any unacknowledged marker or local latch
  exists, and a storage probe failure refuses too. The remaining window is
  narrow: if marker persistence fails transiently while the shared channel
  itself is down, the affected worker refuses immediately, but another worker
  whose probe finds storage healthy can still admit traffic until the affected
  worker's immediate retry or its next record/pre-call writes the shared
  marker. That window closes as soon as a retry succeeds (or the operator
  clears the incident id); a process that crashes before retrying loses that
  local incident, and persistent shared-storage failure keeps every worker
  refusing through probe failures.
- The vendor is resolved from an exact `vendor_map` entry first, then
  `custom_llm_provider` (top-level or under `litellm_params`), then the
  `provider/model` prefix. A bare model name resolves to `default` in
  `resolve_vendor`, but the logger requires bare public aliases to be in
  `vendor_map` so pre-call and success use one consistent vendor identity.
- Vendors that are not configured are skipped by the callback rather than
  blocking unrelated providers; in the pre-call hook this is configurable with
  `fail_closed=True`.

The package never stores provider credentials or API keys. Use your provider
SDK's normal credential configuration; the state file holds budgets, spend
totals, renewal dates, limits, and alert flags only.

## State file

The state file is a small JSON document with `version: 1` and a `vendors`
object. Decimals are stored as strings for exact round trips.

Every mutating call (`configure_vendor`, `record_spend`) holds an exclusive
`fcntl.flock` on the sibling lock file `state.json.lock` across the whole
load-modify-save cycle, so several processes (for example LiteLLM proxy workers)
do not lose updates. The lock file is created at mode `0600`. Writes use a
temporary file in the same directory followed by an atomic replace, with mode
`0600` for the state file and `0700` for a newly created state directory. Reads
use the atomically replaced file without taking the lock; `status` does not write
the state file. POSIX only: without `fcntl`, mutating calls fail closed with
`StateError`.

```json
{
  "vendors": {
    "openai": {
      "day": "2026-12-21",
      "hard_alerted": false,
      "hard_limit_pct": "100",
      "remaining_balance": "100",
      "renewal_date": "2026-12-31",
      "soft_alerted": true,
      "soft_limit_pct": "80",
      "spent_today": "8.00"
    }
  },
  "version": 1
}
```

A `fail_closed=True` LiteLLM callback also keeps a shared sibling marker file
`state.json.accounting_failure` (mode `0600`) holding an incident `id`, the
exception `type`, and `message`. It is written atomically under the state
`fcntl.flock`, and every worker's pre-call hook reads it under the same lock or
verifies that the latch storage can be atomically written and replaced when no
marker is present. A marker-write failure raises `SpendLatchError` with an
incident id and sets an in-process latch so the local worker still refuses;
its next pre-call retries the shared marker write before deciding so other
workers learn of the incident. Clearing requires an incident id and is a locked
compare-and-delete against that acknowledged id: read
`accounting_failure()["id"]`, then call `clear_accounting_failure(expected_id)`
(or `SpendGovernorLogger.clear_accounting_failure(expected_id)`). An old or
wrong-id clear changes nothing and returns `False`, leaving both shared markers
and local latches intact.

## License

MIT. See [LICENSE](LICENSE).
