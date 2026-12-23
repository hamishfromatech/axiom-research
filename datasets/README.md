# Datasets

One card per dataset that may be public: source, licence, size, and what the dataset is for.

| Dataset | Card | Source | Licence | Status |
|---|---|---|---|---|
| `ds-dolly15k-rows-v1` | [ds-dolly15k-rows-v1.md](ds-dolly15k-rows-v1.md) | `databricks/databricks-dolly-15k` @ `bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a` | CC-BY-SA-3.0 | build not run — `UNTESTED — NOT RUN ON GPU` |

## Kept out, and why

A dataset whose licence is unclear, or whose data is not ours to redistribute, stays out.

- **A-Coder CLI session corpus** — rows are internal work data; not redistributable.
- **Harness-adapter task bundles** — eight of the eleven bundles carry `source_license: UNVERIFIED`
  in their `task.toml`; the source repository licence has not been read, so the bundles stay out
  until it is recorded.
- **`yahma/alpaca-cleaned`** — third-party instruction data used by the guide's recipe
  (`CC-BY-4.0`, 51,760 rows, read 2026-12-03). It is not ours and no copy is stored here; its
  card is on Hugging Face.
