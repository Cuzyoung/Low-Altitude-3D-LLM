# SelfBench Auto

> Shared GPU server: read and follow [docs/OPERATIONS.md](docs/OPERATIONS.md)
> before starting any model service. In particular, stop vLLM after every inference
> window, verify GPU memory is released, and restore `/blob/thinking.py`.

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

Event labels are domain-specific audited states rather than extra question types. Current static
rules include traffic/person configurations and `flood_affected_infrastructure`, which requires a
lifted water region and an adjacent lifted building/vehicle mask; it does not claim water depth,
damage, or future risk.

Every formal QA must include 2D evidence, 3D query evidence, cross-modal checks, a deterministic fact,
and one unique A-D answer. LLMs may summarize, rewrite, and perform a language-level answer
consistency check, but the fact engine owns the gold answer.

All released annotations are English-only. The deterministic fact templates, VLM/LLM prompts,
scene summaries, questions, options, answers, and canonical query records carry the `en` language
contract. A non-English LLM rewrite is discarded in favor of the deterministic English template,
and the validation stage fails closed if a published question or option contains non-Latin script.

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

Single-image, multi-image, and video scenes are first-class inputs. Each manifest row must provide
exactly one of `images` or `video`.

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
python3 -m selfbench index   --input-root /images-root   --layout subdirs   --output manifests/scenes.jsonl   --source mixed-aerial-corpus
```

For a flat image directory with a fixed number of images per scene:

```bash
python3 -m selfbench index   --input-root /flat-images   --layout flat   --images-per-scene 4   --output manifests/scenes.jsonl
```

Set `--images-per-scene 1` for single-image scenes. They use the dedicated one-view validation
policy in `inputs.single_image_min_support_views`; synchronized multi-image scenes retain a
two-view default. Long-flight video uses one key-frame mask per entity as the minimum because an
object may occur in only one reconstruction key frame. The mask must still lift to valid points in
the same MapAnything map. When an object persists, dense SAM2 propagation through the original
video adds multi-frame evidence; it is enrichment rather than a requirement for every entity.

For one video per scene:

```bash
python3 -m selfbench index \
  --input-root /videos \
  --layout videos \
  --output manifests/videos.jsonl \
  --source UrbanVideoBench
```

Video frames are extracted deterministically in `00_ingest` with FFmpeg. The default uniformly
samples `inputs.video_frame_count` frames. To reproduce a precomputed point cloud exactly, put its
original zero-based frame indices in the manifest:

```json
{
  "scene_id": "urban-video-000001",
  "environment_id": "urban-video-000001",
  "images": [],
  "video": "/data/videos/scene.mp4",
  "video_frame_indices": [0, 8, 16, 24, 32, 40, 48, 56],
  "source": "UrbanVideoBench",
  "metadata": {}
}
```

The extracted image paths, source frame indices, video probe information, and sampling method are
stored in `00_ingest/video_frames/frames.json`. Both downstream branches consume the same frames.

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

## Import the initial SelfBench assets

The initial-asset project emits one JSONL row per selected scene, including its source dataset,
source image set or video, point-cloud path, and exactly two question assignments. Importing it
validates the 15 type IDs, both assignment slots, unique scene IDs, and optional balanced slicing:

```bash
python3 -m selfbench import-assets \
  --input /path/to/initial-assets/outputs/seed-20260831/scenes.jsonl \
  --output manifests/pilot-15.jsonl \
  --scene-count 15 \
  --seed 20260831
```

Balanced slicing is enforced at both taxonomy levels. The importer first derives the
minimum-variance feasible target for all 15 minor types, then selects scenes inside the fixed
per-dataset quotas. It fails instead of silently emitting a skewed slice. Expected counts are:

- 15 scenes / 30 slots: exactly 2 per minor type;
- 50 scenes / 100 slots: 6 or 7 per minor type (population variance `2/9`);
- 1,500 scenes / 3,000 slots: exactly 200 per minor type.

The report records `target_by_question_type_id`, observed counts, min/max, variance, and balance
status. The downstream evidence-preserving max-flow solver retains these exact requested quotas.
`selfbench doctor` recomputes the same target for formal initial-asset manifests and rejects legacy
or manually edited manifests whose minor-type counts differ before any model service is started.
Refill manifests are exempt because they preserve missing slots from the original balanced ledger.

For small pilots, fetch only the referenced files:

```bash
python3 -m selfbench fetch-assets \
  --manifest manifests/pilot-15.jsonl \
  --output-root pilot_data \
  --output-manifest manifests/pilot-15.local.jsonl \
  --blob-manager /home/aiscuser/tools/blob_manager.py
```

For manual Blob inspection or download on this server, use the wrapper that adds
the bundled AzCopy binary to `PATH`:

```bash
cd /home/aiscuser/gzy-56/lyf
bash blob_manager.sh
```

Then run `download <blob_path> <server_path>` inside the prompt. For example,
`download /sj0521 /root/nyp2/3D-anything/data_sj/refDrone_train`.

For the full 1,500-scene build, do not invoke AzCopy once per file. Mirror the ten
dataset roots used by the five supported datasets with two controlled directory-level
downloads at a time, then resolve every production manifest against that local cache:

```bash
python3 scripts/prefetch_source_cache.py \
  --cache-root /data/3D-Self-Bench/source-cache \
  --blob-manager /home/aiscuser/tools/blob_manager.py \
  --workers 2
```

Completed roots have durable markers under `.selfbench-bulk/`, so reruns reuse them.
The controller fails closed if a manifest asset is absent from the cache; it does not
silently mix cached and per-file downloads.

The checked-in pilot manifest resolves to 15 scenes across five datasets: 9 single-image scenes,
3 multi-image scenes, and 3 video scenes. It references 39 local assets (15 PLY, 21 images, and
3 videos) and carries 30 assignments covering all 15 question types.

The Phase-2 slice is now also local at `manifests/pilot-50.local.jsonl`: 50 scenes balanced as ten
per dataset, with 30 single-image, ten synchronized multi-image, and ten video scenes. Its 119
referenced files (59 images, ten videos, and 50 PLY files) occupy about 1.8 GiB. Production doctor
passes with no missing/invalid assets; all 50 legacy PLY files require a MapAnything dense sidecar.
That historical slice was selected by the former coverage-only heuristic and ranges from 3 to 10
assignments per minor type. It remains an audit artifact and must not seed a release build. The
corrected reference slice is `manifests/pilot-50-balanced.jsonl` with 6–7 assignments per minor
type; `manifests/full-1500.jsonl` is the production manifest with exactly 200 per type.

## Audit a completed run and derive 3D model inputs

The Phase-2 run has a dependency-free, scene-level quality audit. It reports all accepted and
rejected attempts by dataset and media type, plus evidence distributions. It deliberately does
not alter production thresholds:

```bash
python3 -m selfbench audit-quality \
  --run runs/pilot50-batch01 \
  --output runs/pilot50-batch01/quality
```

The first read-only 3D LLM converter turns canonical point-index roles into a specially colored
PLY. It preserves point order and all non-RGB fields, writes to a separate derived directory, and
records source/output digests, role colors, observer basis, and overlap policy:

```bash
python3 -m selfbench convert-3d \
  --questions runs/pilot50-batch01/dataset/questions.jsonl \
  --output runs/pilot50-batch01/model_inputs/colored-pointcloud
```

Use `--limit N` for a bounded smoke test or repeat `--qa-id <id>` to select exact questions. The
canonical `scene.ply`, role `.npz`, and `query.json` are never overwritten. Bbox, point-feature,
and model-token converters remain separate future adapters.

For an independent metric-scale audit, run the calibration script inside the MapAnything
environment (it needs NumPy, OpenCV, and Pillow). It treats AVIMath metric QA as an external
annotation proxy, never as LiDAR ground truth:

```bash
.venvs/mapanything-prod/bin/python scripts/audit_external_geometry.py \
  --run runs/pilot50-batch01 \
  --output runs/pilot50-batch01/external_geometry \
  --avimath-annotations /path/to/avi-math_10k_ans.json \
  --aircop-annotations /path/to/Sim3_VQA_train.json \
  --aircop-annotations /path/to/Real2_VQA_train.json \
  --aircop-annotations /path/to/Sim5_VQA_train.json \
  --aircop-annotations /path/to/Sim6_VQA_train.json \
  --floodnet-annotations /path/to/FloodNet/train.json \
  --ladi-annotations /path/to/LADI/train.json \
  --urban-annotations /path/to/UrbanVideo/MCQ.json
```

## Run

The default config uses deterministic demo providers and is safe for a smoke test:

```bash
python3 -m selfbench run   --manifest manifests/scenes.jsonl   --output runs/demo   --config configs/default.json   --workers 4
```

The fixed-revision production stack is configured in
[`configs/production.json`](configs/production.json). It uses local HTTP services for the visual
and reconstruction branches, a command adapter for fusion, and Qwen3.5-35B-A3B through a local
vLLM service. Do not start those services by hand on this shared server. First run the read-only
preflight:

```bash
python3 -m selfbench doctor \
  --config configs/production.json \
  --manifest manifests/pilot-15.local.jsonl
```

Then run a bounded GPU inference window. The outer wrapper is the required entry point: it only
evicts the exact `/blob/thinking.py` keepalive, terminates the complete model-service process group
on success, failure, timeout, or interruption, verifies GPU memory is clear, and restores the
keepalive.

```bash
python3 scripts/gpu_inference_window.py \
  --run-dir runs/pilot-real/gpu-window \
  --gpus 0,1,2,3,4,5,6,7 \
  --model-revision selfbench-prod-bundle-20260831 \
  --timeout-seconds 3300 \
  -- python3 scripts/run_production_window.py \
       --manifest manifests/pilot-15.local.jsonl \
       --output runs/pilot-real \
       --scene-id <scene-id> \
       --workers 1
```

The production launcher currently assigns GPUs 0–3 to Qwen/vLLM TP4, GPU 4 to the visual expert
stack, GPU 5 to MapAnything, and leaves GPUs 6–7 free. It stops vLLM and both expert services in a
`finally` block. A run is not complete unless `services/services.json` reports
`all_services_stopped=true` and `gpu-window/gpu-window.json` reports
`keepalive_restored=true`.

For the frozen 1.5K ledger, use the full-production controller. The batch index, target ledger, and
reserve manifest are external handoff inputs and are not stored in this annotation repository. A
read-only invocation validates exact 1,500/3,000/15×200 coverage, 150 ten-scene shards, one shared
parent-ledger digest, and reserve availability:

```bash
python3 scripts/run_full_production.py \
  --batch-index /data/selfbench-production-inputs/target/batches.jsonl \
  --target-manifest /data/selfbench-production-inputs/target/full-1500.remote.jsonl \
  --reserve-manifest /data/selfbench-production-inputs/reserve/all.remote.jsonl
```

Add `--execute`, `--staging-root`, `--output`, and `--source-cache-root` to start annotation:

```bash
python3 scripts/run_full_production.py \
  --batch-index /data/selfbench-production-inputs/target/batches.jsonl \
  --target-manifest /data/selfbench-production-inputs/target/full-1500.remote.jsonl \
  --reserve-manifest /data/selfbench-production-inputs/reserve/all.remote.jsonl \
  --source-cache-root /data/3D-Self-Bench/source-cache \
  --staging-root /data/3D-Self-Bench/staging \
  --output /data/3D-Self-Bench/run \
  --workers 3 \
  --execute
```

The default production epoch combines 20 ten-scene ledger batches. One resident
Qwen/visual/MapAnything bundle therefore processes 200 target scenes plus all of their
batched evidence refills, while the next epoch is prepared concurrently. The doctor accepts
multiple shard IDs only when they share the same parent ledger contract.

Question types are not forced onto an evidence-ineligible scene. The global assignment solver
may exchange slots across completed scenes while preserving every original assignment ID and the
exact 15-by-200 quota. A scene is accepted only with two distinct evidence-backed QA outputs, and
the final full-ledger gate verifies exactly 1,500 accepted scenes, two QA per scene, all 3,000
assignment IDs exactly once, and 200 QA for every type.

Production video annotation uses sparse selected-frame SAM2 tracking by default. The controller
stops all model services after each bounded window, verifies keepalive restoration, and releases
accepted staging data unless `--keep-staging` is set. Previously attempted scenes are not rerun.

For additional command adapters, commands are executed as argument arrays without a shell. The
supported placeholders are:

- `{task}`
- `{request}`: input JSON written by the pipeline
- `{output}`: response JSON the adapter must create

The complete provider contract is documented in [`adapters/README.md`](adapters/README.md). The
doctor checks config types, placeholders, executables, adapter files, duplicate scene IDs, missing
images, environment counts, and single-view scenes. Demo providers are reported as warnings so a
contract smoke cannot be mistaken for a production-model run.

Use `--workers 1` for a single local GPU. The production service bundle has been validated with
`--workers 3`; each scene has a state file and completed stages are skipped by default.

Useful commands:

```bash
python3 -m selfbench status --output runs/production
python3 -m selfbench run --manifest manifests/scenes.jsonl --output runs/production   --config configs/production.json --scene-id scene-000001-acde1234
python3 -m selfbench stage --manifest manifests/scenes.jsonl --output runs/production   --config configs/production.json --scene-id scene-000001-acde1234 --name fusion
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

If fusion produces no stronger audited event, the production adapter may emit one neutral
static scene-state event from a fused entity and its support-surface region. The rule consumes
only entities and regions that independently passed the 2D mask and 3D lift gates, records its
participant, region, point-query inputs, rule ID, and audit meaning, and never invents motion or
intent. Examples include `normal_traffic`, `pedestrian_safe_position`, and neutral
`vehicle_ground_context` or `object_region_context` states. The production config keeps schema
version 1 and uses `pipeline_revision=static-state-fusion-v2` so stale completed scene states are
recomputed.

## Implementation status

The visual, MapAnything, fusion, and Qwen adapters are implemented. Real-model runs now cover all
three media shapes: AVIMath single image, AirCopBench synchronized multi-image, and an
UrbanVideoBench 140-frame video. Sparse selected-frame SAM2 propagation is the production default;
dense propagation remains available as explicit enrichment, while a same-frame
SAM2-mask-to-MapAnything-point query remains valid with one-view entity support. The real video
run produced 30 fused entities, four regions, ten Situated/Scene QA, and passed validation. Its
run-level export correctly failed closed because the frozen two-slot plan requested an Event type
for which the scene had no auditable event; cross-scene assignment must supply that slot in a
multi-scene run. External-reference domain calibration and the full 1,500-scene build remain open.
A FloodNet production run also passed end to end: it
reconstructed 170,254 points, fused 24 entities and five regions, programmatically audited a flood
state, and published its exact assigned Scene + Event pair. A subsequent CPU facts rebuild on the
same frozen scene graph generated all 15 question types. In particular, Event participant choices
now include the audited participant even when that entity is outside the default top four; the
existing Qwen-rendered final QA remains the earlier 14-candidate run until the next GPU pilot.
A content-appropriate LADI pilot was fetched as one PNG + one PLY and also passed: 172,914 points,
16 fused entities, three regions, nine candidate types, and the exact assigned Situated + Scene
pair. The pilot-only prefilter did not alter the frozen 1,500-scene initial asset.
The global assignment solver was first exercised on existing real UrbanVideoBench and AirCopBench
candidates: two unavailable original slots were exchanged across scenes, producing exactly two
questions per scene with all four requested type quotas unchanged. The auditable result is stored
at `runs/real-assignment-exchange-smoke-v1/report.json`. Phase 2 is now complete: the original 50
scenes plus deterministic same-dataset reserves required 62 total attempts; 50 scenes were accepted
and 12 were rejected without lowering evidence. Three automatic refill rounds preserved all 100
original assignment IDs, and the final export contains exactly 50 scenes / 100 questions / 100
answers / 100 audits across all 15 types after 72 evidence-preserving slot reassignments. The
completion gate passed every ledger, quota, and QA-ID check and reports `completed_with_rejections`.
`dataset/rejections.jsonl` retains all failed attempts and `dataset/completion.json` is the final
machine-readable acceptance certificate.

The post-run quality auditor now summarizes all 62 attempts by dataset and media shape without
changing evidence thresholds. The first read-only 3D input converter is also implemented: it
turns canonical role point indices into specially colored PLY files while preserving point order
and recording source/output digests. A 15-type contract run converted one real QA per type.

The persistent-epoch refactor was validated on a real 20-scene GPU run with three concurrent
scene workers. One model startup served both target and batched refill passes, selected-frame video
tracking processed only the benchmark frames, service cleanup passed, and the keepalive was
restored. An offline replay of the static-state fallback over 30 frozen real fused graphs increased
event-capable scenes from 4 to 26; the exact 60-slot global max-flow assignment then passed without
lowering evidence thresholds.

The current production-readiness audit, double-stream architecture diagram, expected output schema,
real-run evidence, and remaining work are documented in
[`docs/pipeline_readiness.html`](docs/pipeline_readiness.html).

## Tests

```bash
cd annotation_pipeline
python3 -m unittest discover -s tests -v
```
