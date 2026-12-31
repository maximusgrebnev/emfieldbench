"""Benchmark cards: immutable regression gates (M1+).

Data lives in the repository at ``benchmarks/cards/*.json`` (schema
``emfieldbench/benchmark-card@0.1``); this package is the runner-facing
code: card loading/validation (:mod:`emfieldbench.benchmarks.card`) and the
envelope-gated runner (:mod:`emfieldbench.benchmarks.runner`).

Lifecycle rules (benchmarks/README.md): cards are immutable once used;
tolerance/formulation revisions create new card versions (new ``id``
suffix), never edits. ``size.model_hash`` pins the card's ``problem`` block
(canonical-JSON sha256, docs/NUMERICAL_CONVENTIONS.md §10); the runner
verifies integrity before solving and fails loudly on mismatch.
"""
from .card import CARD_SCHEMA, KNOWN_OBSERVABLES, Card, Observable, discover_cards, load_card
from .hardware import (
    DEFAULT_HARDWARE_DIR,
    HARDWARE_CARD_SCHEMA,
    HardwareBenchmarkResult,
    HardwareCard,
    HardwareObservable,
    HardwareObservableResult,
    discover_hardware_cards,
    format_hardware_benchmark_markdown,
    load_hardware_card,
    run_hardware_benchmarks,
    run_hardware_card,
    write_hardware_benchmark_plot,
)
from .runner import (
    RC_FAIL,
    RC_PASS,
    RC_REFUSED,
    CardResult,
    ComponentResult,
    exit_code_for,
    format_report,
    run_card,
    run_cards,
)

__all__ = [
    "CARD_SCHEMA",
    "DEFAULT_HARDWARE_DIR",
    "HARDWARE_CARD_SCHEMA",
    "KNOWN_OBSERVABLES",
    "RC_FAIL",
    "RC_PASS",
    "RC_REFUSED",
    "Card",
    "CardResult",
    "ComponentResult",
    "HardwareBenchmarkResult",
    "HardwareCard",
    "HardwareObservable",
    "HardwareObservableResult",
    "Observable",
    "discover_cards",
    "discover_hardware_cards",
    "exit_code_for",
    "format_hardware_benchmark_markdown",
    "format_report",
    "load_card",
    "load_hardware_card",
    "run_card",
    "run_cards",
    "run_hardware_benchmarks",
    "run_hardware_card",
    "write_hardware_benchmark_plot",
]
