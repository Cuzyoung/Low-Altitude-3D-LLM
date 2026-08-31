# Model adapter contract

The pipeline invokes adapters as isolated commands. Copy `adapter_template.py`, connect the model in
the relevant handlers, and configure the command with all three placeholders:

```json
{
  "backend": "command",
  "command": [
    "python3", "/absolute/path/to/my_adapter.py",
    "--task", "{task}", "--request", "{request}", "--output", "{output}"
  ]
}
```

The adapter reads one request JSON and atomically creates one response JSON. Large tensors and point
clouds stay in NPZ/PLY files; JSON contains absolute or run-relative references. Standard output and
standard error are captured beside the request. A non-zero exit, timeout, invalid JSON, or absent
response fails only that scene and is resumable.

Required top-level responses:

- `annotate_scene`: `views`, `entities`, `regions`, `event_candidates`.
- `reconstruct_scene`: `map_path`, `views`, `primary_repeat`.
- `fuse_cross_modal`: `map_path`, `observers`, `entities`, `regions`, `events`, `cross_modal`.
- `summarize_scene`: a non-empty `summary`, with normalized metadata as optional fields.
- `rewrite_qa`: `questions`, mapping QA IDs to rewritten strings.
- `answer_check`: `answers`, mapping QA IDs to independently predicted A-D letters.

Before a production run, execute:

```bash
python3 -m selfbench doctor \
  --config configs/production.json \
  --manifest manifests/scenes.jsonl
```

`doctor` checks configuration types, command placeholders, executables, adapter paths, duplicate
scene IDs, missing images, environment counts, and single-view scenes without running any model.
