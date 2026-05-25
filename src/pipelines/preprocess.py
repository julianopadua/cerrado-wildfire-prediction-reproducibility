# src/pipelines/preprocess.py
"""CLI entry point for stage dataset assembly.

Dispatches to `src.preprocessing.ablation_builder`.
"""

from __future__ import annotations

from src.preprocessing.ablation_builder import main

if __name__ == "__main__":
    raise SystemExit(main())
