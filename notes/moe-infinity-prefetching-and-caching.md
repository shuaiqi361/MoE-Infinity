# MoE-Infinity: Activation-Aware Expert Prefetching & Caching — Implementation & Integration Blueprint

> **Goal of this doc.** Let a human or an AI agent (a) read the paper and *match every concept to the exact
> code*, (b) know **which components must be built** to reproduce the prefetching feature, (c) understand the
> **engineering / optimization / design work** that makes it fast, and (d) **port it into a different
> codebase**. It is a map *and* a build sheet.
>
> **Paper:** *MoE-Infinity: Efficient MoE Inference on Personal Machines with Sparsity-Aware Expert Cache*
> (arXiv 2401.14361v3, local `2401.14361v3.pdf`).
> **Reference implementations (the only models that actually run the prefetch path):**
> `moe_infinity/models/grok.py` (✅ complete, end-to-end) and `moe_infinity/models/arctic.py`
> (⚠️ predict/prefetch wired but compute is a placeholder — see §8). DeepSeek/Mixtral are examples only.
> **Source pinned at commit `a55a2b4`.**

---

## 0. How to read this doc

- **Just want the idea + paper mapping?** → §1, §4, §11.
- **Reproducing the feature from scratch?** → §3 (component checklist), §4 (algorithms), §5 (perf engine).
- **Porting into your own inference stack?** → §9 (integration blueprint) + §3 MUST/OPT tags.
- **Need to find a specific function fast?** → §10 jump table.

Two things to internalize immediately (full detail in §8):
1. **Prediction lives in Python (`moe_infinity/memory/`); execution + caching + I/O live in C++ (`core/`, the
   "Archer" engine).** They meet at a handful of pybind calls.
2. **The paper's *Algorithm 1* eviction (composite priority score) is in an OFFLINE Python sim that is NOT in
   the serving path** (`expert_cache.py`/`expert_priority_score.py`, commented out at
   `runtime/model_offload.py:106`). Production eviction is a simpler **LFU + a "protected set" of predicted
   experts**, implemented in C++. The intelligence that makes the cache *sparsity-aware at runtime* is the
   prediction feeding that protected set — not the score formula.

---

## 1. The big picture

MoE inference on one consumer GPU: the **full model lives in host DRAM / SSD**; only **dense params**
(attention, embeddings, router, shared experts) stay pinned in GPU. **Routed experts are streamed in on
demand.** PCIe (≈16–32 GB/s) is the bottleneck, so MoE-Infinity *predicts which experts upcoming layers will
need and copies them early*, overlapping transfer with compute.

```
                 ┌──────────────────── Python "BRAIN"  (moe_infinity/memory/) ─────────────────────┐
 router/gate ──► ExpertTracer ──► ExpertPredictor ──► ExpertPrefetcher ─┐  (paper's novel algorithm)
   decision      (build EAM)      (match history +     (order by score,  │
                                   layer decay)         protect + enqueue)│
                 └───────────────────────────────────────────────────────┼─────────────────────────┘
                                                                          │ pybind calls
                                                       replace_cache_candidates / enqueue_prefetch / fetch_tensors
                                                                          ▼
                 ┌───────────────────── C++ "ENGINE"  (core/, "Archer") ──────────────────────────┐
                 │ ArcherTaskPool (priority queue + per-GPU I/O threads)  → async disk→host→GPU copy │
                 │ ExpertDispatcher (dual-queue fetch/exec pipeline)      → run experts, overlap I/O │
                 │ Memory pools (pinned host, device) + AIO (SSD) + 3 CUDA streams + fused kernels   │
                 │ Caching + LFU eviction with a protected candidate set                             │
                 └────────────────────────────────────────────────────────────────────────────────┘
```

- **Prediction decides** *what* to load, *in what order*, and *what not to evict*.
- **The engine decides** *how/when bytes move* and *runs the experts while more bytes are still moving*.

---

## 2. The reference path: Grok, end-to-end

`moe_infinity/models/grok.py` — `SyncGrokMoeBlock.forward` is the canonical, complete implementation. Read it
first; everything else is a variation.

```python
# grok.py:34  (annotated)
def forward(self, hidden_states):
    # ---- A. ROUTING (standard MoE) ----
    router_logits = self.gate(hidden_states)                       # (tokens, n_experts)
    routing_weights = F.softmax(router_logits, dim=1, ...)
    routing_weights, selected_experts = torch.topk(routing_weights, self.top_k, dim=-1)
    router_mask = one_hot(selected_experts, n_experts) ... → (tokens, n_experts) bool   # which token→which expert
    routing_weights_mask = ... → (tokens, n_experts) float                              # the gate weights
    expert_index = selected_experts.reshape(batch, seq, top_k)

    # ---- B. TRACE + PREDICT + PREFETCH  (the paper's contribution) ----
    for i in range(batch_size):                                    # per SEQUENCE (own forecast)
        seq_id = self.seq_id_list[i]
        expert_matrix = self.expert_predictor.predict(seq_id, expert_index[i], self.layer_id)
        self.expert_prefetcher.prefetch_experts(self.layer_id, expert_matrix)

    # ---- C. DISPATCH (C++ engine runs the experts, overlapping fetch+compute) ----
    self.expert_executor.dispatch_local(self.layer_id, hidden_states, router_mask, routing_weights_mask)
    final_hidden_states = self.expert_executor.wait_dispatch_local()   # blocks until all experts done

    return final_hidden_states.reshape(batch, seq, hidden_dim), router_logits
```

Three phases — **A** is vanilla MoE routing, **B** is the prefetch feature, **C** is the performant execution
engine. Each maps to a component family below.

---

## 3. Component inventory — what you must build

Tags: **[MUST]** = required for the feature to work & be correct; **[PERF]** = optimization that makes it
fast; **[OPT]** = situational / nice-to-have.

| # | Component | Role | File(s) | Tag |
|---|-----------|------|---------|-----|
| C1 | **Expert Activation Matrix (EAM)** per request | record routing history | `memory/expert_entry.py`, `memory/expert_tracer.py` | **MUST** |
| C2 | **EAM Collection (EAMC)** + cosine match | predict future from similar past requests | `memory/expert_tracer.py:find_most_similar` | **MUST** |
| C3 | **Predictor** (history match + layer-proximity decay) | turn current partial EAM → predicted EAM for all future layers | `memory/expert_predictor.py` | **MUST** |
| C4 | **Prefetcher** (order by score, protect, enqueue) | translate predicted EAM → engine load orders | `memory/expert_prefetcher.py` | **MUST** |
| C5 | **`(layer,expert) → tensor_id` map** | name experts the engine understands | `runtime/model_offload.py:557` | **MUST** |
| C6 | **Async copy primitive** `enqueue_prefetch` | non-blocking disk/host→GPU | `core/prefetch/...EnqueuePrefetch`, `task_scheduler.cpp` | **MUST** |
| C7 | **Protect-from-eviction primitive** `replace_cache_candidates` | keep predicted experts resident | `core/prefetch/...ReplaceCacheCandidates` | **MUST** |
| C8 | **On-demand blocking fetch** `fetch_tensors` / `AcquireTensor` | correctness fallback for mispredictions | `archer_prefetch_handle.cpp:91,228` | **MUST** |
| C9 | **GPU expert cache + eviction** (LFU + protected set) | bound VRAM, decide what to drop | `task_scheduler.cpp:RemoveCachedSparseNode`, `expert_dispatcher.cpp:FindExpertEvict` | **MUST** |
| C10 | **Per-sequence `seq_id` lifecycle** | one EAM per request, broadcast to layers | `entrypoints/big_modeling.py:168` | **MUST** |
| C11 | **Dual-queue fetch/exec dispatcher** | overlap weight fetch with expert compute | `core/parallel/expert_dispatcher.cpp` | **PERF** |
| C12 | **3 CUDA streams** (H2D / D2H / compute) | concurrent copy + compute | `core/memory/stream_pool.h` | **PERF** |
| C13 | **Per-tensor pipelined H2D copy** | overlap disk-read with H2D within an expert | `core/model/model_topology.cpp:Node::SetDevice` | **PERF** |
| C14 | **Pinned host memory pool** | DMA at full PCIe bandwidth | `core/memory/*host*`, `memory_pool.cpp` | **PERF** |
| C15 | **Priority async disk I/O (AIO)** | SSD tier; high-prio (on-demand) preempts low-prio (prefetch) | `core/aio/` | **PERF/OPT** |
| C16 | **Fused CUTLASS MoE FFN kernel** | 3 GEMMs + SiLU in one launch | `extensions/kernel/fused_moe_mlp.*`, `core/parallel/expert_module.cpp` | **PERF/OPT** |
| C17 | **Multi-GPU expert hashing + RPC** | scale beyond 1 GPU | `distributed/*` | **OPT** |
| C18 | **EAMC checkpoint / trace replay / oracle** | warm start, reproducibility | `expert_tracer.load_trace`, `ArcherConfig.trace_path`/`perfect_cache` | **OPT** |

**Minimum to reproduce the paper's idea correctly:** C1–C10 (+ a basic synchronous expert runner).
**To match the paper's *latency*:** add C11–C16.

---

## 4. The algorithms (paper ↔ code, in detail)

### 4.1 Tracing — build the EAM  *(C1, paper §4.3)*
`ExpertTraceEntry.matrix` is an `(num_layers, num_experts)` int array; `matrix[l,e]` = #tokens routed to
expert `e` at layer `l`. One per in-flight request (keyed by `seq_id`).
```python
# expert_tracer.py:78
def update_entry(self, seq_id, expert_list, layer_idx):
    expert_counter = Counter(expert_list.flatten().tolist())
    for key, count in expert_counter.items():
        self.trace[seq_id].matrix[layer_idx, key] += count
```
- **iEAM** (iteration EAM) = the per-decode-step routing passed in as `expert_list`.
- **rEAM** (request EAM) = this accumulating matrix. (Paper §4.3.)

### 4.2 Prediction — match history + decay  *(C2, C3; paper §4.5)*
The "predictor" is similarity search over past requests, **not** a learned model (paper App. A explains why
post-hoc learned predictors fail). Two steps:

**(a) Find the closest historical request** by cosine distance over *future* layers:
```python
# expert_tracer.py:94  find_most_similar(matrix, layer_idx)
trace_collection_copy[:, :(layer_idx+1), :] = 1e-9        # mask the past (already-executed layers)
normalize each layer to a probability dist
cos = CosineSimilarity(replicate(current_EAM), trace_collection)   # over layers
min_idx = argmin(1 - mean(cos, dim=layers))               # most similar past request
return self.trace_collection[min_idx]                     # its EAM = our prediction
```
This is the paper's **PredictEAM**: extrapolate the current request from the most similar stored rEAM.

**(b) Apply layer-proximity decay** so near layers count more than far ones:
```python
# expert_predictor.py:12   layer_decay_func = lambda x, l, L: -1/(L+1)*(x-l) + 1
# expert_predictor.py:17
def predict(self, seq_id, expert_list, layer_idx):
    self.tracer.update_entry(seq_id, expert_list, layer_idx)            # trace this layer
    expert_matrix = self.tracer.find_most_similar(current.matrix, layer_idx)
    expert_matrix[:layer_idx, :] = 0                                    # drop the past
    for l in range(layer_idx, self.num_layers):
        expert_matrix[l] = (expert_matrix[l] + 1e-8) * self.layer_decay_func(l, layer_idx, self.num_layers)
    return expert_matrix          # predicted EAM for ALL remaining layers, weighted by proximity
```
This is the paper's `(1 - (i-l)/L)` layer-proximity term (§4.5 step ❸, Algorithm 1 line 12). **Key design:**
prediction covers *all remaining layers at once*, which is what gives a long prefetch lead time.

### 4.3 Prefetch ordering — protect + enqueue  *(C4, C5, C6, C7; paper §4.6)*
```python
# expert_prefetcher.py:42
def prefetch_experts(self, layer_id, expert_matrix):
    expert_list = [ (self.expert_tensor_map[(i,j)], expert_matrix[i,j])
                    for i in range(layer_id, num_layers) for j in range(num_experts)
                    if expert_matrix[i,j] > 0 ]
    ordered = sorted(expert_list, key=lambda x: x[1], reverse=True)     # highest predicted weight first
    tensor_ids = [x[0] for x in ordered]
    self.archer_engine.replace_cache_candidates(tensor_ids)            # C7: PROTECT predicted set
    for tensor_id in tensor_ids:
        gpu_id = self.archer_engine.get_node_default_device([tensor_id])
        self.archer_engine.enqueue_prefetch(tensor_id, gpu_id)         # C6: async copy (priority 1)
```
Two effects: (1) tell the engine "never evict these — they're coming", (2) queue the copies nearest-first.

### 4.4 EAMC maintenance  *(C2; paper §B.1)*
`finish_entry` writes a completed EAM into the fixed-capacity collection, preferring empty slots else evicting
the **least-accessed non-persistent** slot (`expert_tracer.py:61`). Capacity = `ArcherConfig.trace_capacity`
(**default 1000**). Paper says a small EAMC (~3% of #requests, 10–120) already captures most patterns.
> ⚠️ Code uses least-accessed replacement; paper §B.1 prescribes min-cosine-distance (diversity-preserving).
> Note this if you want paper-faithful EAMC behavior.

---

## 5. The execution engine — what makes it performant *(C11–C16; paper §4.6, §B.2)*

This is the half the paper compresses into "we integrated prefetching into PyTorch with one I/O thread per
GPU." The repo's `ExpertDispatcher` (`core/parallel/expert_dispatcher.cpp`) is where latency is actually won.

### 5.1 Dual-queue fetch/exec pipeline *(C11)* — the centerpiece
Per GPU: **1 fetch thread** (`GPUFetchFunc`) + **N exec threads** (`GPUExecFunc`), with two queues:
```
input_queue_[gpu]  (experts needing weights)        exec_queue_[gpu]  (weights resident, ready to run)
```
`enqueue_expert` routes each expert by cache state:
```cpp
// expert_dispatcher.cpp:130 Enqueue()
if (expert_node->node->device.is_cuda()) {        // CACHE HIT → skip fetch, straight to compute
    exec_queue_[gpu].Push(exec_args);
} else {                                          // MISS → fetch thread will pull weights first
    input_queue_[gpu].Push(args);
}
```
- **Fetch thread**: `input_queue.Pop` → evict if needed → `Node::SetDevice(dev, on_demand=true, stream)`
  (the actual H2D) → push to `exec_queue`.
- **Exec thread**: `exec_queue.Pop` → gather this expert's tokens → `MoEMLP::forward(input, stream)` →
  `OutputFunc` scatters the weighted result into `final_hidden_states_`.

**Why it's fast:** while the fetch thread is copying expert *k+1*'s weights, an exec thread is already running
expert *k*. Fetch-I/O and compute run concurrently on **separate non-blocking CUDA streams**. Cache-hit
experts bypass the fetch queue entirely.

### 5.2 Decoupled enqueue → notify → wait
```python
# expert_executor.py:dispatch_local
set_inputs(hidden, mask, weights); set_expected_queue(num_fired_experts)
for e in fired: enqueue_expert(layer, e, gpu, False)
notify_fetch_start()            # ← only now do fetch threads start draining
... wait_dispatch_local() → WaitHiddenStates()  blocks on pending_==0
```
`notify_fetch_start` is separate so the dispatcher sees the *whole* batch of experts before it starts — better
scheduling. `set_expected_queue(n)` sets a `pending_` counter; each finished expert decrements it;
`pending_==0` wakes the waiter (`expert_dispatcher.cpp` `SetExpectedQueue`/`OutputFunc`/`Wait`).

### 5.3 Three CUDA streams *(C12)* — `core/memory/stream_pool.h`
Per GPU: stream 0 = **H2D** (prefetch copies), 1 = **D2H** (eviction), 2 = **compute** (exec threads add their
own non-blocking streams too). Independent streams = copy-in, copy-out, and compute all overlap.

### 5.4 Per-tensor pipelined H2D *(C13)* — `Node::SetDevice` in `core/model/model_topology.cpp`
An expert is several tensors (gate/up/down). The copy pipelines disk-read with H2D *within* the expert:
```cpp
for (tensor_id : node->tensor_ids) {
    ReadTensor(tensor_id, host_ptr + off, on_demand);                  // SSD → pinned host (CPU)
    CudaMemcpyAsync(dev_ptr + off, host_ptr + off, sz, H2D, h2d_stream);  // host → GPU (async)
}
cudaStreamSynchronize(h2d_stream);
```
Reading tensor *i+1* from disk overlaps the async H2D of tensor *i*.

### 5.5 Pinned host memory + priority AIO *(C14, C15)*
- `HostMemoryPool` allocates **page-locked (pinned)** host buffers → DMA at full PCIe bandwidth
  (`core/memory/`, ratio ~0.8–0.9). Experts not on GPU live here; overflow → SSD.
- `core/aio/` is a **priority async I/O** layer: on-demand reads go to the **high-priority** queue and
  preempt speculative prefetch reads (low-priority). This is how a misprediction doesn't get stuck behind a
  queue of wrong guesses. Paper §B.2: "one independent I/O thread per GPU … saturates PCIe 4.0."

### 5.6 Fused CUTLASS MoE FFN *(C16)* — `extensions/kernel/fused_moe_mlp.*`, `expert_module.cpp:ForwardHelper`
One kernel computes `down( silu(gate(x)) * up(x) )` — 3 GEMMs + activation fused via CUTLASS epilogues,
eliminating 2 kernel launches and intermediate global-memory writes. Used for DeepSeek/Mixtral expert types.

### 5.7 Prefill vs decode, and runtime eviction *(C9)*
- **Decode (batch==1):** if VRAM is short, evict the least-used cached expert (`FindExpertEvict`, LFU on
  `incache_visit_count`) to make room.
- **Prefill (batch>1):** set a `gpu_overload_` flag, force the fetch, and evict *after* use — prefill touches
  many experts so steady-state caching doesn't apply.
- Engine-level eviction `RemoveCachedSparseNode` (`task_scheduler.cpp:236`): sort resident experts by visit
  count, evict least-used that are **not in the protected `candidates_` set** and **not executing**, using
  `try_lock` (non-blocking — never stall the pipeline on a busy expert).

---

## 6. Memory hierarchy & cache sizing (consolidated)

```
 SSD  ──(AIO, priority queues, 1MB blocks)──►  PINNED HOST DRAM  ──(CudaMemcpyAsync, H2D stream)──►  GPU VRAM
 cold, whole model                            ~0.8–0.9 × RAM                                        ~0.9 × VRAM
```
- **Pinned in GPU (never streamed):** attention, embeddings, router/gate, **shared experts**, the
  `first_k_dense_replace` dense layers.
- **Expert cache size = leftover VRAM** = `VRAM × device_memory_ratio − dense_bytes` (`GetSparseCacheLimit`).
  Dynamic: long context grows KV-cache → expert cache shrinks → more on-demand fetching (paper Fig. 8).
- **Scope:** the GPU expert cache is **global per GPU**, keyed by node/tensor id — shared across all requests,
  layers, and decode steps (not per-request). The EAMC is likewise global, persistent, checkpointable.
- **Knobs** (`utils/config.py` `ArcherConfig`): `device_memory_ratio`=0.9, `host_memory_ratio`=0.9,
  `trace_capacity`=1000, `prefetch`=False(!), `num_threads`=1, `trace_path`, `perfect_cache`.

---

## 7. Wiring & lifecycle (how the pieces connect)

**Setup** (`runtime/model_offload.py`):
- `expert_tracer = ExpertTracer(capacity, config)`; `expert_predictor = ExpertPredictor(config)`;
  `expert_predictor.add_tracer(tracer)` (lines 102–104).
- `archer_engine = prefetch_handle(checkpoint, device_memory_ratio)` (the C++ engine, line 173).
- `expert_prefetcher = ExpertPrefetcher(config)`; `expert_prefetcher.set_archer_engine(archer_engine)`
  (521–522); `expert_prefetcher.expert_tensor_map = {(layer,exp):id}` built via `parse_expert_id` (557–564).
- `expert_executor = DistributedExpertExecutor(...)`; `.set_expert_dispatcher(expert_dispatcher)` (188, 606).
- **Inject into every MoE block** (612–657): each recognized block gets `.archer_engine`, `.expert_executor`,
  `.expert_prefetcher`, `.expert_tracer`, `.expert_predictor`, `.expert_tensor_map`, and
  `module.layer_id = module_idx + first_k_dense_replace`.
- `setup_archer_hooks(model)` registers pre/post forward hooks on offloaded modules:
  pre → `archer_engine.begin` (=`AcquireTensor`, blocking on-demand fetch + evict), post → `archer_engine.end`
  (=`ReleaseTensor`, evict previous layer). This is the rolling-window streaming for dense/non-expert params.

**Per request** (`entrypoints/big_modeling.py:_configure_hook`, ~168):
```python
self.seq_id_list = [self.engine.expert_tracer.create_entry() for _ in range(batch_size)]
for module in self.engine.expert_layer_modules: module.seq_id_list = self.seq_id_list
```

**Per layer:** the block forward (§2) runs A→B→C; `finish_entry` is called when the request ends to fold its
EAM into the EAMC.

---

## 8. Caveats & gotchas (read before trusting any single file)

1. **Arctic is not end-to-end.** `arctic.py:forward` does routing + `predict` + `prefetch_experts` but then
   `return torch.zeros(...), expert_mask` — it **does not dispatch/compute** experts in this wrapper. So for a
   *complete* predict→prefetch→dispatch→compute→combine reference, **use Grok**. Arctic is useful only to see
   the trace/prefetch hooks in a second model.
2. **Paper Algorithm 1 (composite priority score) is offline-sim only.** `expert_cache.py` +
   `expert_priority_score.py` (policies `lru/lfu/lru_ds/priority`, score = `topo × predicted × frequency`) are
   **commented out of serving** (`model_offload.py:106`) and used for the trace studies / ablations + unit
   test `tests/python/unit/test_memory_priority_score.py`. **Production eviction = LFU + protected set** (C9).
   They share intent ("don't evict what's needed soon") but differ numerically.
3. **DeepSeek/Mixtral don't call the Python prefetcher.** `deepseek.py`/`mixtral.py`/`switch_transformers.py`/
   `nllb_moe.py` have the predict/prefetch calls absent or commented out; they rely on the engine's on-demand
   fetch + topology fills. Confirm with
   `grep -rn "prefetch_experts\|expert_predictor.predict" moe_infinity/models`.
4. **`ArcherConfig.prefetch` defaults to `False`** — there's a master switch; don't assume prefetch is on.
5. **`prefetch_tensors`/`PrefetchTensors` is effectively a no-op** (`archer_prefetch_handle.cpp:190`); the real
   async path is `enqueue_prefetch`. Don't be fooled by the name.
6. **EAMC tensor is hard-coded to `cuda:0`** (`expert_tracer.py:26`); `find_most_similar` runs a GPU cosine
   sim each layer (cheap: paper §B.1 <1% of decode latency, ~21µs/query under 1K EAMs).
7. **`top_k=2` is hard-coded in Grok's mask build** (`grok.py:53`); generalize for other `top_k`.

---

## 9. Integration blueprint — porting to a new codebase

### 9.1 The abstraction boundary you must provide
The Python brain (C1–C5, C10) is framework-agnostic NumPy/torch and ports almost verbatim. It only needs your
runtime to expose **four primitives** (replace the Archer engine with your own):
```
async_prefetch(expert_id, gpu)        # C6  non-blocking copy host/disk → GPU
protect(set_of_expert_ids)            # C7  mark experts un-evictable this step
fetch_blocking(expert_ids)            # C8  synchronous copy (misprediction fallback / correctness)
is_resident(expert_id) -> bool        # cache-state query for the dispatcher fast-path
```
Plus an expert runner that, given resident weights, computes the expert and scatters the weighted output.

### 9.2 Recommended port order
1. **C1–C3 (tracer+predictor):** copy `expert_entry.py`, `expert_tracer.py`, `expert_predictor.py`; remove the
   `cuda:0` hard-code (make device a param); keep the EAM/EAMC/cosine/decay logic intact.
2. **C5 map + C4 prefetcher:** build `(layer,expert)→your_id`; port `prefetch_experts` against your 4 primitives.
3. **C10 lifecycle:** mint a `seq_id` per request; call `predict`+`prefetch_experts` right after your router,
   *before* expert compute, once per sequence.
4. **C8 fallback + C9 cache/eviction:** ensure any non-resident expert is fetched on access; implement
   "LFU + never-evict-protected". This alone gives correctness + the core latency win.
5. **C11–C16 (perf):** add a fetch/exec thread split, ≥2 CUDA streams, pinned host buffers, per-tensor
   pipelined copy, and (optionally) a fused FFN kernel. These close the gap to the paper's numbers.

### 9.3 Invariants to preserve (the "smart parts")
- Prediction spans **all remaining layers**, not just the next one (long lead time).
- Order copies by **predicted weight × layer-proximity decay** (nearest/likeliest first).
- **Predicted experts are protected from eviction**; everything else is LFU — *this* is what makes the cache
  sparsity-aware at runtime.
- Prefetch is **non-blocking and overlaps compute**; on-demand fetch is **high-priority and preempts** prefetch.
- **Cache hit bypasses the fetch path**; only misses pay I/O.
- Predict **per sequence** (heterogeneous batches each get their own forecast).

### 9.4 What you can skip for a first cut
AIO/SSD tier (keep everything in host DRAM), multi-GPU RPC, fused CUTLASS kernels, encoder/decoder split
(needed only for encoder-decoder MoE like Switch/NLLB; decoder-only models set `num_encoder_layers=0`).

---

## 10. Function index (jump table)

| Concern | Symbol | Location |
|---|---|---|
| Reference forward (complete) | `SyncGrokMoeBlock.forward` | `models/grok.py:34` |
| Second instrumented model (placeholder compute) | `SyncArcticMoeBlock.forward` | `models/arctic.py:34` |
| EAM dataclass | `ExpertTraceEntry` | `memory/expert_entry.py:6` |
| Mint per-request trace | `ExpertTracer.create_entry` | `memory/expert_tracer.py:54` |
| Record routing → EAM | `ExpertTracer.update_entry` | `memory/expert_tracer.py:78` |
| Predict via cosine match | `ExpertTracer.find_most_similar` | `memory/expert_tracer.py:94` |
| Fold EAM into EAMC | `ExpertTracer.finish_entry` | `memory/expert_tracer.py:61` |
| Predict + layer decay | `ExpertPredictor.predict` | `memory/expert_predictor.py:17` |
| Order + protect + enqueue | `ExpertPrefetcher.prefetch_experts` | `memory/expert_prefetcher.py:42` |
| Build (layer,expert)→id map | (loop) | `runtime/model_offload.py:557` |
| Inject components into blocks | (loop) | `runtime/model_offload.py:610-659` |
| Per-request seq_id lifecycle | `MoE._configure_hook` | `entrypoints/big_modeling.py:168` |
| Dispatch experts (Python) | `dispatch_local` / `wait_dispatch_local` | `distributed/expert_executor.py:32,61` |
| **Dual-queue dispatcher** | `ExpertDispatcher::Enqueue/GPUFetchFunc/GPUExecFunc/OutputFunc/Wait` | `core/parallel/expert_dispatcher.cpp:130,245,436,498,576` |
| Expert MLP + fused kernel | `MoEMLP::ForwardHelper` / `fused_moe_ffn_into` | `core/parallel/expert_module.cpp:480`, `extensions/kernel/fused_moe_mlp.*` |
| Async prefetch (engine) | `EnqueuePrefetch` → `EnqueueTask` | `core/prefetch/archer_prefetch_handle.cpp:214`, `task_scheduler.cpp:82` |
| Protect predicted set | `ReplaceCacheCandidates` | `archer_prefetch_handle.cpp:203`, `task_scheduler.h:66` |
| On-demand blocking fetch | `FetchTensors`/`AcquireTensor` | `archer_prefetch_handle.cpp:228,91` |
| Engine eviction (LFU+protect) | `RemoveCachedSparseNode` / `FindExpertEvict` | `task_scheduler.cpp:236`, `expert_dispatcher.cpp:226` |
| Per-tensor pipelined copy | `Node::SetDevice` | `core/model/model_topology.cpp` |
| Expert cache size | `GetSparseCacheLimit` | `core/model/model_topology.cpp` |
| 3 CUDA streams | `TorchStreamPool` | `core/memory/stream_pool.h` |
| Pinned host / device pools | `HostMemoryPool`/`DeviceMemoryPool` | `core/memory/memory_pool.cpp` |
| Priority disk I/O | `ArcherPrioAioHandle` | `core/aio/archer_prio_aio_handle.*` |
| pybind surface | `enqueue_prefetch/replace_cache_candidates/fetch_tensors/begin/end` + `ExpertDispatcher` | `core/python/py_archer_prefetch.cpp` |
| Offline-sim cache (paper Alg.1) | `ExpertCache`, `priority_score` | `memory/expert_cache.py`, `expert_priority_score.py` |
| Config knobs | `ArcherConfig` | `utils/config.py:14` |
| Model glue | `parse_moe_param`, `parse_expert_id` | `utils/hf_config.py:22,103` |

---

## 11. Paper ↔ code cross-reference

| Paper (§) | Code |
|---|---|
| EAM / iEAM / rEAM (§4.3) | `ExpertTraceEntry.matrix`; iter slice = `expert_list` arg to `update_entry` |
| EAMC + cosine match `PredictEAM` (§4.5) | `ExpertTracer.trace_collection` + `find_most_similar` |
| Layer-proximity weight `(1-(i-l)/L)` (§4.5 ❸, Alg.1 l.12) | `ExpertPredictor.layer_decay_func`; `topo_expert_score` (sim) |
| Enhance cache w/ prefetching (§4.6) | `prefetch_experts` + `enqueue_prefetch` + H2D stream |
| Enhance cache w/ location info (§4.6) | dense + shared experts pinned; `first_k_dense_replace`; topo score |
| Algorithm 1 Expert Cache Retrieval (§4.7) | **sim:** `expert_cache.py`+`priority_score`; **prod:** `RemoveCachedSparseNode`+`replace_cache_candidates`+on-demand `AcquireTensor` |
| One I/O thread/GPU, pinned mem, PCIe saturation (§B.2) | `num_threads`, `HostMemoryPool` pinned, AIO, H2D stream, `GPUFetchFunc` |
| EAMC capacity, ~40K EAMs/160MB, 21µs/query (§B.1) | `trace_capacity` (default 1000); GPU cosine sim |
| Failure recovery: checkpoint EAMC (§B.2) | `load_trace` / `trace_path` / `perfect_cache` |
| Multi-GPU expert hashing (§B.2) | `distributed/devicemap_manager.py`, RPC in `distributed/expert_*.py` |

---

*Pinned to commit `a55a2b4`. If `deepseek.py`/`mixtral.py` later add `predict()`/`prefetch_experts()`, if
`arctic.py` gains real dispatch, or if `model_offload.py:106` un-comments `ExpertCache`, update §8 accordingly.*
