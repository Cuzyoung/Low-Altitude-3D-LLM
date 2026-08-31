# SelfBench 2D/3D Annotation Pipeline

A fully automated, scene-centric pipeline that constructs the same multiple-choice QA from:

1. source 2D scene images for a visual MLLM track; and
2. a reconstructed point-cloud map for a 3D LLM track.

The source corpus may contain thousands of unrelated scenes and does not need paired language.
The pipeline generates visual metadata, grounded summaries, cross-modal entities, facts, and QA
itself. There is no human approval stage.

## Scope

The emitted benchmark has three groups and fifteen types:

- **Situated**: clock direction, distance choice, range order, pair direction, compositional grounding.
- **Scene**: object recognition, semantic count, object relation, relational grounding, layout/topology.
- **EventState**: state classification, participant grounding, location grounding, evidence selection,
  and rule-defined severity.

Every formal QA must include 2D evidence, 3D query evidence, cross-modal checks, a deterministic fact,
and one unique A-D answer. LLMs may summarize, rewrite, and independently check answers, but the fact
engine owns the gold answer.

## Install and enter through the CLI

```bash
cd annotation_pipeline
python3 -m pip install -e .
selfbench --help
```

Installation is optional during development:

```bash
cd annotation_pipeline
python3 -m selfbench --help
```

If Python reports `No module named selfbench`, first confirm the current directory is the project
folder above, or install it with `python3 -m pip install -e .`. Some managed login shells change the
working directory during startup, so use the installed `selfbench` command in that environment.

## Input layout

The recommended layout is one directory per scene. Images inside a scene may have any names.

```text
/images-root/
├── scene-000001/
│   ├── view-01.jpg
│   └── view-02.jpg
├── scene-000002/
│   ├── camera-a.png
│   ├── camera-b.png
│   └── camera-c.png
└── ...
```

Build a manifest:

```bash
python3 -m selfbench index \
  --input-root /images-root \
  --layout subdirs \
  --output manifests/scenes.jsonl \
  --source mixed-aerial-corpus
```

For a flat image directory with a fixed number of images per scene:

```bash
python3 -m selfbench index \
  --input-root /flat-images \
  --layout flat \
  --images-per-scene 4 \
  --output manifests/scenes.jsonl
```

A manifest row is deliberately dataset-agnostic:

```json
{
  "scene_id": "scene-000001-acde1234",
  "environment_id": "scene-000001-acde1234",
  "images": ["/abs/view-01.jpg", "/abs/view-02.jpg"],
  "source": "mixed-aerial-corpus",
  "metadata": {}
}
```

If multiple scenes share an environment, replace their `environment_id` values before running so
the deterministic split keeps that environment atomic.

## Run

The default config uses deterministic demo providers and is safe for a smoke test:

```bash
python3 -m selfbench run \
  --manifest manifests/scenes.jsonl \
  --output runs/demo \
  --config configs/default.json \
  --workers 4
```

Production models are isolated behind command providers. Copy
`configs/command.example.json`, replace the four adapter paths, then run the same command.
Commands are executed as argument arrays without a shell. Supported placeholders are:

- `{task}`
- `{request}`: input JSON written by the pipeline
- `{output}`: response JSON the adapter must create

Start from [`adapters/adapter_template.py`](adapters/adapter_template.py) and follow the complete
response contract in [`adapters/README.md`](adapters/README.md). Before allocating GPUs, run the
read-only preflight:

```bash
python3 -m selfbench doctor \
  --config configs/production.json \
  --manifest manifests/scenes.jsonl
```

It checks config types, placeholders, executables, adapter files, duplicate scene IDs, missing
images, environment counts, and single-view scenes. Demo providers are reported as warnings so a
contract smoke cannot be mistaken for a production-model run.

Use `--workers 1` for a single local GPU, or raise it only when the adapters handle device
scheduling. Each scene has a state file and completed stages are skipped by default.

Useful commands:

```bash
python3 -m selfbench status --output runs/production
python3 -m selfbench run --manifest manifests/scenes.jsonl --output runs/production \
  --config configs/production.json --scene-id scene-000001-acde1234
python3 -m selfbench stage --manifest manifests/scenes.jsonl --output runs/production \
  --config configs/production.json --scene-id scene-000001-acde1234 --name fusion
python3 -m selfbench export --output runs/production
python3 -m selfbench doctor --config configs/production.json --manifest manifests/scenes.jsonl
python3 -m selfbench print-config
```

## Stage contract

```text
00_ingest
  -> validate scene/images and freeze provenance
10_visual
  -> objects, regions, captions, event proposals, cross-view IDs
20_3d
  -> MapAnything map, camera poses, primary/repeat geometry
30_fusion
  -> lift 2D masks, cluster 3D points, back-project, unified scene graph
40_metadata
  -> LLM/VLM grounded scene summary because source language is absent
50_facts
  -> deterministic Situated/Scene/Event facts and gold values
60_qa
  -> four-option modality-neutral QA, optional LLM rewrite/check
70_validation
  -> automatic 2D, 3D, cross-modal, answer, and schema gates
final
  -> per-scene questions, separated answers, audit records, summary
```

No stage may silently infer a missing prior artifact. A failed provider or validation gate marks that
scene as failed and leaves its state and logs for resumption.

## Per-scene outputs

Every scene preserves all eligible questions by group and type:

```text
runs/<run>/scenes/<scene-id>/
├── 00_ingest/scene.json
├── 10_visual/metadata.json
├── 20_3d/reconstruction.json
├── 30_fusion/scene_graph.json
├── 40_metadata/scene_summary.json
├── 50_facts/
│   ├── situated.jsonl
│   ├── scene.jsonl
│   ├── event.jsonl
│   └── all.jsonl
├── 60_qa/
│   ├── situated/<five type files + all.jsonl>
│   ├── scene/<five type files + all.jsonl>
│   ├── event/<five type files + all.jsonl>
│   ├── all_questions.jsonl
│   └── all_answers.jsonl
├── 70_validation/report.json
├── final/
│   ├── questions.jsonl
│   ├── answers.jsonl
│   ├── audit.jsonl
│   └── summary.json
└── state.json
```

The run-level `dataset/` directory aggregates every completed scene and also writes
`by_subbench/` and `by_type/` views.

Provider requests, responses, standard output, and standard error are stored in the corresponding
stage directory. Before every retry the previous response is removed, so a failed adapter can never
silently reuse stale model output.

## Production provider requirements

### Visual response

The visual adapter must return `views`, `entities`, `regions`, and `event_candidates`.
Each entity/region needs stable IDs and image evidence. Masks may be file paths or encoded by an
adapter-specific artifact referenced in JSON.

### Reconstruction response

The MapAnything adapter must return `map_path`, recovered `views` with positions/orientations,
and `primary_repeat` stability metadata. Large arrays remain in NPZ/PLY files and are referenced
from JSON.

### Fusion response

The fusion adapter owns mask lifting, 3D clustering, cross-view association, back-projection, and
threshold checks. It returns one scene graph with `observers`, `entities`, `regions`, `events`,
and `cross_modal`. Object centers and boxes are validator-only fields and are never copied into
model-visible questions.

### LLM response

The LLM adapter handles three tasks:

- `summarize_scene`: produce a grounded summary and normalized metadata;
- `rewrite_qa`: return a `questions` mapping from QA ID to rewritten question text;
- `answer_check`: return an `answers` mapping used only as an automatic consistency gate.

The deterministic fact engine always assigns the gold letter after options are shuffled.

## Tests

```bash
cd annotation_pipeline
python3 -m unittest discover -s tests -v
```
