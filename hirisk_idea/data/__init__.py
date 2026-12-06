"""Dataset loaders for Healthcare, Finance, and Law high-risk benchmarks."""

from .loaders import (
    DomainDataset,
    load_acs_income,
    load_compas,
    load_domain_dataset,
    load_german_credit,
    load_heart_disease,
)

__all__ = [
    "DomainDataset",
    "load_acs_income",
    "load_compas",
    "load_domain_dataset",
    "load_german_credit",
    "load_heart_disease",
]
