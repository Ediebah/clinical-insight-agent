# In-memory adapter and truncation example

A small key-free example of the existing in-memory data adapter, for learning
the adapter contract without setting up a database or an LLM. The data is
constructed in the script itself: no PHI, no confidential data, no network.

## Run it

With the full dependencies installed (see the root README), from the
repository root:

```bash
.venv/bin/python examples/in_memory_adapter.py
.venv/bin/python -m pytest tests/test_research_workflow.py -k in_memory_adapter_example -q
```

Expected output:

```text
Normal read: 20 rows, columns x, y
Copy isolation: source x[0] is still 0 after changing the copy
Approved run_spec: completed for 20 rows (error: None)
Truncated read: DataFrameAdapter.read returned 20 rows; it does not enforce the refusal
run_spec refused truncated frame: The cohort is truncated; narrow it before analysis
Note: a source identity or a successful read does not establish data provenance or clinical validity.
```

## What it shows

- **Normal read.** `DataFrameAdapter(source).read()` returns a copy of the
  in-memory frame: changing the copy does not change the source. An approved
  `run_spec` call then runs on a fresh copy. Because direct in-memory mode
  analyses the rows as supplied, the specification sets
  `population="all rows"`, `exclusions=[]`, `sql=""` and
  `data_source="in-memory dataframe"`.
- **Truncated data.** Marking the frame with `attrs["truncated"] = True` does
  not stop `DataFrameAdapter.read()`: it still returns a copy, because the
  adapter only contributes data access. The refusal lives in `run_spec`,
  which raises `ValueError: The cohort is truncated; narrow it before
  analysis` instead of silently modelling an incomplete cohort.

## Limits

A source identity such as `"in-memory dataframe"` is a caller assertion, not
proof of where the data came from, and a successful read does not establish
data provenance or clinical validity. The adapter does not define the study
population, establish data quality, or authorize sensitive information; the
caller must retain whatever query or process constructed the frame
separately. See [data adapters](../docs/ADAPTERS.md) for the full contract.
