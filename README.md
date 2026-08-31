# Low-Altitude-3D-LLM

This branch contains the automated data-annotation pipeline used to construct
cross-modal 2D/3D multiple-choice QA for SelfBench.

## Annotation pipeline

The implementation lives in [`annotation_pipeline/`](annotation_pipeline/). It provides:

- a scene-centric CLI for indexing, annotation, validation, resumption, and export;
- 15 QA types across Situated, Scene, and Event sub-benchmarks;
- provider interfaces for visual models, MapAnything reconstruction, 2D/3D fusion, and LLMs;
- deterministic gold-answer generation and automatic cross-modal validation;
- per-scene artifacts plus run-level exports; and
- unit tests and production-readiness checks.

```bash
cd annotation_pipeline
python3 -m unittest discover -s tests -v
python3 -m selfbench --help
```

The repository does not contain source datasets, point clouds, generated benchmark assets,
model weights, or private service configuration.
