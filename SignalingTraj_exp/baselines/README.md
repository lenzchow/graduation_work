# Baselines

Use the same split definition as the proposed models for fair comparisons. Never add private data or model weights to Git.

## Included baselines

- [MoveSim](MoveSim/): upstream source with its MIT license and provenance recorded alongside it. Dataset files are excluded.
- [TimeGeo](TimeGeo/): TimeGeo-specific implementation extracted from the supplied baseline file, with only its required helper functions.
- [Markov](Markov/): first-order station-transition baseline using the shared CoST-Diff split and evaluator.
