"""Dissemination feature module.

Measures how far injected cancer cells spread away from the primary tumor in a
zebrafish larva. It follows the same Clean Architecture layers as the
angiogenesis module and talks to it only through `src/shared/`.

Rules:
    - Never import from a sibling module under `src/modules/`.
    - Put code that both modules need in `src/shared/`.
    - Keep inward dependencies: domain <- application <- infrastructure.
"""
