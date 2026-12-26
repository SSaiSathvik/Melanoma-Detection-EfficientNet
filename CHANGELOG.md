# Changelog

## Training and final evaluation

- Reserve 15% of the training pool for validation and leave the supplied test set intact.
- Route B0, B1 and B2 through the same trainer. Run final evaluation separately.
- Distinguish reported test metrics from epoch-level validation curves and document the limits of the archived scripts.

## Evaluation and architecture

Added the architecture diagram, two synthetic prediction examples, and a local manifest audit with tests for group and file overlap. The archived numerical results remain unchanged.
