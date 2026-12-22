# Reproducing the RTX 4090 experiment

Start with `python replay.py`. This is an offline reconstruction from recordings. A new GPU run is optional.

## What the replay measures

Measurements date from 2026-12-22 UTC. The host exposed a 24 GB RTX 4090, an AMD EPYC 75F3, a CPU quota equivalent to 13.6 cores and a RAM limit of 59,127 MiB. Linux, Python 3.12.3, NVIDIA driver 595.112.13, CUDA compiler 12.8.93, GNU 13.3.0. The model was Unsloth Qwen4-35B-A3B UD-Q4_K_M. The two GGUF shards total 35,184,587,040 bytes. The file size alone does not determine the resident footprint.

1. The client used the native llama.cpp `/completion` endpoint on loopback. [protocol.py](runner/protocol.py) tokenizes a short Python retry exercise and pads it with synthetic test cases, preserving the instruction and bug. Each length has its own input token hash. Tokenization precedes the request timer.
2. The server ran one slot, 8 threads for both prefill and decode, an 8,192-token context, F16 K and V, batch size 512 and microbatch size 256. Temperature 0, seed 42, 128 generated tokens, EOS ignored, speculative decoding disabled. The client and server both disabled prompt reuse. Check `cache_n=0` and `prompt_n=length`.
3. An auto-fit check and five manual probes identified the lowest feasible tested CPU split with at least 1 GiB of sampled headroom. Each probe used a warm-up and a test. The harness then restarted the server for groups A, B and C in order. Each group warmed both lengths, then alternated the order of the two lengths over five rounds. Only `phase=measure` from this completed run enters the results.
4. Each event in `trace.jsonl` is `[elapsed_ms, content_bytes, terminal]`. First text is the first event with positive content length, measured from just before the HTTP request. Completion is the terminal event. A chunk can contain multiple tokens. `after_first_ms` is the median of individual completion-minus-first differences. Subtracting two group medians can yield a different result.
5. Server prompt throughput uses prompt tokens divided by prompt-processing seconds. For this build, the first output token comes from the prompt logits. The server reports 127 decode steps for 128 output tokens. Recheck `decode_tps = 127000 / predicted_ms`. SSE event counts do not enter that calculation.
6. [meter.py](runner/meter.py) samples process and device counters before and after each request and periodically with a 250 ms wait between polls. Sample times include the time spent polling. The GPU model buffer comes from startup logs. `min_free_mib` is the lowest recorded free memory in a cell, while `median_free_floor_mib` is the median of request minima. CPU memory mappings are not necessarily resident. Short transients can escape sampling.

### A useful cross-check

At 4,096 tokens, the first-text ratio is `2625.0427 / 765.9258 = 3.4273`. The total medians are 3,826.1089 and 1,678.6514 ms. Model buffer change is `(21657.78 - 18073.78) / 1024 = 3.50 GiB`. Median sampled free-memory floor rises by `(5030 - 1602) / 1024 = 3.35 GiB`. The two memory counters answer different questions.

The first launch stopped after A. The default logs had no model buffer lines. Its ten measured requests, two warm-ups and twelve placement checks are excluded. The second launch added `-lv 4` and reran the entire sequence. Its three placement logs all report 42/42 layers offloaded, even though the tensor overrides change GPU memory use. An earlier preflight also added cgroup v1 support.

## Optional new hardware run

Use a dedicated Linux machine with one visible NVIDIA GPU, a working CUDA compiler, a C++ toolchain, CMake, Git, curl, `nvidia-smi`, readable `/proc` and cgroup counters. Allow ample space for weights, build and logs. The harness checks for a 24 GB card, at least 21,000 MiB initially free, a host limit of at least 44,000 MiB, at least 32,000 MiB available and eight CPU threads. A different card or host changes the comparison.

These commands fetch external code and roughly 33 GiB of model weights. Review the upstream terms first. Use an existing machine. No scripts create, stop or pay for cloud instances. The optional collector starts a server bound to loopback only. Use an isolated host and do not expose or forward its port.

```bash
set -euo pipefail
git clone --depth 1 --branch b13171 https://github.com/ggml-org/llama.cpp.git llama.cpp
test "$(git -C llama.cpp rev-parse HEAD)" = 88405c1afe4557e6e90e078650d94d61a3a568aa
cmake -S llama.cpp -B build -DGGML_CUDA=ON -DGGML_NATIVE=ON \
  -DCMAKE_CUDA_ARCHITECTURES=native -DLLAMA_BUILD_SERVER=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --target llama-server -j 6
rev=9bf175881f7277a5721b020e78d42b0983b07cb1
repo=https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF
mkdir -p weights/UD-Q4_K_M
for part in 00001 00002
do
  file=Qwen4-35B-A3B-UD-Q4_K_M-$part-of-00002.gguf
  curl -fL --retry 2 "$repo/resolve/$rev/UD-Q4_K_M/$file" -o "weights/UD-Q4_K_M/$file"
done
python runner/collect.py --server build/bin/llama-server \
  --weights weights --out local-run --minutes 40
```

The collector checks both GGUF sizes and full SHA-256 digests before server startup. Review `local-run/report.md` and the startup logs. If the selected CPU layers are exactly 0/4/8, run `python replay.py --run local-run --out local-check`. A different feasible split remains a separate experiment. Completion times vary with CPU, memory, driver, workload and expert selection. The collector timeout limits local work. You must release any rented hardware yourself.

## What is included

The two JSONL files preserve numeric traces, counters, byte lengths and content hashes. They contain no user source files or generated answer text. Startup logs here are **extracts** with only the reported offload count and model buffer sizes. The public manifest preserves original full-log digests separately, records the extract digests, replaces transient port numbers with `PORT`, and leaves out account and billing fields. The excluded attempt has its own diagnostic summary.

The engine, protocol, monitor, report, loopback fixture and lock file match the recorded versions. `runner/collect.py` is a public adapter around the same engine. `runner/limits.py` contains only the process timer. Provider-specific setup and billing helpers were removed. The mock stream exercises protocol failures only. No mock data enter the CSVs. The replay and adapter have separate purposes. Rebuilding the chart offline does not constitute an independent GPU replication.

The output hashes agree within each five-request cell and differ between placements at the same prompt length. There is no claim about answer quality, equivalent token sequences, cached turns, other GPUs or a specific hardware bottleneck. The benchmark does not provide tail-latency estimates.
