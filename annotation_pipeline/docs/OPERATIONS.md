# SelfBench shared-server operating rules

These rules are mandatory and take precedence over normal pipeline operations.

1. Before any GPU work, inspect `nvidia-smi` and the owning processes.
2. `/blob/thinking.py` is the GPU keepalive process. Stop it only when a real model
   task is ready to start; do not stop it during code, data, or CPU-only preparation.
3. vLLM must run only for an active inference window. After success, failure, or
   interruption, stop the vLLM server and all of its workers. Verify with both
   `pgrep -af vllm` and
   `nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader`.
4. After every GPU task, confirm that model processes released their GPU memory,
   then restart `/blob/thinking.py` and verify that it owns all expected GPUs.
5. Never treat an idle vLLM server as the keepalive process. It may retain GPU
   memory without satisfying the server-retention policy.
6. Record start time, stop time, GPU allocation, model revision, exit status, and
   keepalive-restoration result in the run directory.
7. Keep `/home/aiscuser/tools/gpu_keepalive_watchdog.sh` running in its own session.
   It checks every 30 minutes and honors the active inference-window pause file;
   after a model window, confirm both the watchdog and `/blob/thinking.py` are alive.

The production launcher must enforce cleanup with a `finally`/trap path; manual
cleanup is not an acceptable primary mechanism.

## Blob access and production source cache

Use the server wrapper because it discovers the bundled AzCopy binary and keeps
AzCopy state in a writable workspace directory:

```bash
cd /home/aiscuser/gzy-56/lyf
bash blob_manager.sh
```

Inside the interactive prompt, decline automatic backup unless it is explicitly
needed, then use:

```text
ls /
find <pattern>
download <blob_path> <server_path>
```

Example:

```text
download /sj0521 /root/nyp2/3D-anything/data_sj/refDrone_train
```

Use per-file manifest downloads only for small pilots. For 1,500-scene production,
use `scripts/prefetch_source_cache.py` to mirror the ten approved five-dataset roots
through directory-level AzCopy calls. Do not mirror the top-level `/sftdata` or
`/Pointcloud-VQA` namespaces. Verify the cache destination and free disk space first.
Pass the same cache to the controller with `--source-cache-root`; missing indexed
assets are fatal.

## Persistent production epochs

The controller groups 20 ten-scene ledger batches into one 200-scene GPU epoch by
default. Qwen, the visual expert service, and MapAnything start once per epoch and stay
resident through the target pass and every evidence-preserving refill round. Use
`--workers 3` on the validated eight-A100 layout. Do not open one model window per
batch or per replacement scene.

The next epoch may be prepared while the current epoch uses the GPUs. Production video
tracking is sparse over deterministic selected frames; dense full-video propagation is
an explicit enrichment mode. Every epoch must exit through
`scripts/gpu_inference_window.py`; success requires stopped services, no remaining
workload GPU PIDs, and restored `/blob/thinking.py`.
