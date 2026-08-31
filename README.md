# Low-Altitude-3D-LLM

This branch contains the automated data-annotation pipeline used to construct
cross-modal 2D/3D multiple-choice QA for SelfBench.

## Annotation pipeline

The implementation lives in [`annotation_pipeline/`](annotation_pipeline/). It provides:

- a scene-centric CLI for indexing, annotation, validation, resumption, and export;
- 15 QA types across Situated, Scene, and Event sub-benchmarks;
- provider interfaces for visual models, MapAnything reconstruction, 2D/3D fusion, and LLMs;
- deterministic gold-answer generation and automatic cross-modal validation;
- canonical point-index queries and a read-only colored-point-cloud 3D converter;
- evidence-quality auditing plus same-dataset automatic refill without lowering thresholds;
- per-scene artifacts plus run-level exports; and
- 27 unit tests and production-readiness checks.

## Repository layout

```text
annotation_pipeline/
├── selfbench/       # dependency-free orchestration, contracts, QA, audit, export
│   └── stages/      # ingest → visual → reconstruct → fusion → metadata/facts → QA → validate
├── adapters/        # Visual, MapAnything, fusion, and Qwen/vLLM production boundaries
├── configs/         # deterministic demo and fixed production configurations
├── scripts/         # bounded GPU inference window and service lifecycle launcher
├── tests/           # contract, assignment, media, audit, converter, and safety tests
└── docs/            # operations rules and the synchronized HTML readiness report
```

Generated manifests, downloaded media/point clouds, model caches, virtual environments, and run
outputs are intentionally excluded from Git. This branch contains the annotation implementation
and documentation only; the initial-asset collector is maintained separately.

```bash
cd annotation_pipeline
python3 -m unittest discover -s tests -v
python3 -m selfbench --help
```

The two newest post-processing entry points are:

```bash
python3 -m selfbench audit-quality --run runs/<run-id> --output runs/<run-id>/quality
python3 -m selfbench convert-3d --questions runs/<run-id>/dataset/questions.jsonl \
  --output runs/<run-id>/model_inputs/colored-pointcloud
```

The repository does not contain source datasets, point clouds, generated benchmark assets,
model weights, or private service configuration.
