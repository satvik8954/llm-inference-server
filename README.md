# LLM Serving Layer

A small serving layer for LLM inference. It lets many clients share one language model on one GPU. Requests go through a Redis priority queue, a scheduler groups them into batches, and a worker runs each batch through TinyLlama-1.1B with Hugging Face Transformers.

The project looks at one question: how do scheduling and batching choices affect throughput and latency when many clients share a model?

## Results

The first scheduler sent a batch as soon as the oldest request had waited 50 ms, even if the worker was busy. Batches stayed at about one request, so batching gave no benefit. The backpressure scheduler waits for a free worker, and waiting requests then go out together.

Peak throughput rose from 0.97 to 5.10 successful requests per second.

| Users | No batching | Eager (original) | Backpressure | Backpressure median latency |
|---|---|---|---|---|
| 2 | 0.95/s, 0% failed | 0.97/s, 0% failed | 1.00/s, 0% failed | 1.6 s |
| 5 | 0.95/s, 0% failed | 0.97/s, 0% failed | 2.02/s, 0% failed | 2.0 s |
| 10 | 0.37/s, 60% failed | 0.32/s, 65% failed | 3.42/s, 0% failed | 2.3 s |
| 15 | 0.15/s, 89% failed | 0.67/s, 57% failed | 4.97/s, 0% failed | 2.5 s |
| 20 | 0.22/s, 88% failed | 0.52/s, 73% failed | 5.10/s, 0% failed | 3.4 s |

Each value is the median of three 60-second runs with one worker on an RTX 3050 laptop GPU (6 GB). Every prompt was unique, answers were capped at 50 tokens, and requests failed after 10 seconds. Simulated users wait for each answer before sending the next request, so these figures do not show behaviour at a fixed arrival rate.

The runs used commit `474cafd`, before the chat template and later worker changes. Raw logs are in [`results/dispatch_experiment`](results/dispatch_experiment).

## How it works

```mermaid
flowchart LR
    C[Clients] -->|POST /infer| A[FastAPI]
    A -->|enqueue| Q[(Pending queue)]
    Q --> S[Batch scheduler]
    S --> B[(Batch queue)]
    B --> W[GPU worker]
    W --> R[(Results)]
    R -->|poll| A
```

The pending queue, batch queue and results all live in Redis.

1. The API stores the request in a sorted set, ordered by priority and then arrival time.
2. The scheduler dispatches when 8 requests are waiting, or when the oldest has waited 50 ms. In backpressure mode it also waits until a worker is free. A Lua script claims each batch atomically.
3. The worker moves the batch to its own in-flight list in one atomic step and drops requests that have already timed out.
4. Requests that exactly match a cached one are answered from memory. The rest run in a single `generate()` call.
5. The API returns the result, or HTTP 408 if the timeout passes first.

Workers send a heartbeat, so the scheduler stops counting a worker that has died.

## Run it

You need Python, Docker for Redis, and ideally an NVIDIA GPU. The measurements used Python 3.13, PyTorch 2.11 and CUDA 12.8 on Windows 11. The model also runs on a CPU, but slowly.

Install PyTorch for your CUDA version first, then the other packages:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

Start Redis:

```bash
docker run -d --name redis -p 6379:6379 redis:7-alpine
```

Then start each of these in its own terminal. The worker downloads about 2.2 GB of model weights the first time.

```bash
python -m worker.worker
```

```bash
uvicorn server.api:app --port 8000
```

For the scheduler, turn on backpressure mode. In PowerShell:

```powershell
$env:DISPATCH_MODE = "backpressure"; python -m server.batch_scheduler
```

In Bash:

```bash
DISPATCH_MODE=backpressure python -m server.batch_scheduler
```

Send a request (Bash):

```bash
curl -X POST http://localhost:8000/infer \
  -H "Content-Type: application/json" \
  -d '{"prompt": "What is the capital of France?", "max_tokens": 50}'
```

`docker compose up` does not run the real model yet, because the worker image has neither PyTorch nor GPU access.

## API

`POST /infer`

| Field | Default | Notes |
|---|---|---|
| `prompt` | required | |
| `system_prompt` | empty | |
| `max_tokens` | 256 | 1 to 2048, but the worker generates at most 512 |
| `priority` | 1 | 2 is served first |
| `timeout_ms` | 10000 | 100 to 120000 |

The response contains `request_id`, `response`, `latency_ms`, `cache_hit` and `batch_size`.

`GET /health` checks the Redis connection. `GET /metrics` returns Prometheus metrics. The scheduler and worker expose their own on ports 9101 and 9102.

## Configuration

Set these as environment variables.

| Variable | Default | Meaning |
|---|---|---|
| `DISPATCH_MODE` | `eager` | `backpressure` waits for a free worker |
| `MAX_BATCH_SIZE` | 8 | Most requests in one batch |
| `MAX_WAIT_MS` | 50 | How long a request waits for others before dispatch |
| `MAX_CACHE_ENTRIES` | 32 | Cached responses per worker |
| `WORKER_ALIVE_TTL_MS` | 5000 | How long a worker counts as alive without a heartbeat |
| `WORKER_ID` | hostname | Must be unique for each worker |
| `WORKER_METRICS_PORT` | 9102 | Must be unique for each worker on a machine |

## Tests and load tests

```bash
python -m pytest
```

Add `--run-slow` to include the tests that load the real model.

With the server running, repeat the backpressure measurements from Bash or Git Bash:

```bash
./run_sweep.sh --scenarios unique --users "2 5 10 15 20" --repeats 3 --results-dir results/my_run
```

Restart the scheduler with `DISPATCH_MODE=eager` to measure the original behaviour, and add `MAX_BATCH_SIZE=1` for no batching.

## Limitations

- Batches are static: a batch must finish before the next one starts.
- The cache matches exact requests only. It stores responses, not the model's attention (KV) cache, although the metrics are still named `kv_cache_*`.
- Cache lookups happen in the worker, so cached requests still wait in the queue.
- If a worker dies and does not restart with the same ID, its current batch is lost and those requests time out.
- The API accepts every request, so an overloaded server times out instead of rejecting early.
- Only one worker has been load-tested.
