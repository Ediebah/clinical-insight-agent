"""Key-free example of the in-memory data adapter and the truncation refusal.

The frame below is constructed in this file: no patient data, no database, no
network and no model or API key. It shows the adapter contract in two steps:

1. ``DataFrameAdapter.read()`` returns an isolated copy of the source frame,
   and an approved ``run_spec`` call runs on that copy.
2. ``read()`` itself does not enforce the truncation refusal: it still returns
   a copy of a frame marked ``attrs["truncated"] = True``. ``run_spec`` is the
   layer that refuses to analyse such a frame.

A source identity such as ``"in-memory dataframe"`` is a caller assertion, and
a successful read does not establish data provenance or clinical validity.

Run:  .venv/bin/python examples/in_memory_adapter.py
Test: .venv/bin/python -m pytest tests/test_research_workflow.py -k in_memory_adapter_example -q
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # run as a standalone script
from agent.research import DataFrameAdapter, run_spec  # noqa: E402

# Direct in-memory mode analyses the rows as supplied, so the specification
# says population="all rows", with no SQL and no exclusions left to apply.
SPEC = {"schema_version": "1.0", "question": "Are constructed x and y associated?",
        "population": "all rows", "outcome": "y", "predictors": ["x"], "method": "association",
        "assumptions": ["Observations are independent", "Exploratory analysis"],
        "exclusions": [], "data_source": "in-memory dataframe", "sql": "",
        "parameters": {"var_a": "x", "var_b": "y"}}


def constructed_frame() -> pd.DataFrame:
    return pd.DataFrame({"x": range(20), "y": range(20)})


def main() -> None:
    source = constructed_frame()
    frame = DataFrameAdapter(source).read()
    print(f"Normal read: {len(frame)} rows, columns {', '.join(frame.columns)}")
    frame.loc[0, "x"] = 999
    print(f"Copy isolation: source x[0] is still {source.loc[0, 'x']} after changing the copy")

    result = run_spec(SPEC, DataFrameAdapter(source).read(), approved=True)
    print(f"Approved run_spec: completed for {result.n} rows (error: {result.error})")

    truncated_source = constructed_frame()
    truncated_source.attrs["truncated"] = True
    truncated_frame = DataFrameAdapter(truncated_source).read()
    print(f"Truncated read: DataFrameAdapter.read returned {len(truncated_frame)} rows; "
          "it does not enforce the refusal")
    try:
        run_spec(SPEC, truncated_frame, approved=True)
    except ValueError as exc:
        print(f"run_spec refused truncated frame: {exc}")
    else:
        raise RuntimeError("run_spec should have refused the truncated frame")

    print("Note: a source identity or a successful read does not establish "
          "data provenance or clinical validity.")


if __name__ == "__main__":
    main()
