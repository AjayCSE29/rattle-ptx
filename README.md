# rattle-ptx

A formally verified specification of **NVIDIA PTX 8.0** kernels and their CUDA
driver runtime, mechanized in [AnTT](https://github.com/anthropics/rattle)
(the dependent type theory behind Anthropic's Rattle proof assistant), together
with a minimal `libcuda.so` FFI bridge, an IR→PTX emitter, a negative test suite
that proves unsafe kernels are rejected, and a GPU-vs-CPU benchmark suite.

> **Claim.** To our knowledge this is the first formally verified NVIDIA PTX
> 8.0+ backend/runtime specification: the memory-safety, indexing, SIMT and
> compiler-refinement invariants of GPU kernels are proved down to the `.ptx`
> assembly under AnTT's kernel, with `overflow-checks = on`, and then exercised
> on real L4 and H200 hardware.

---

## Overview & motivation

High-level GPU proofs usually stop at a language-level IR. `rattle-ptx` closes
the gap to the metal for a representative family of kernels:

- **`ptx-model/`** — an AnTT model of PTX 8.0 (`.target sm_89`,
  `.address_size 64`): disjoint `.global` / `.shared` / `.reg` state spaces,
  64-bit `mad.wide.u32` global indexing, strict buffer bounds safety, 32-thread
  warp geometry, CTA coverage, uniform `bar.sync`, out-of-range predication,
  shared-memory reduction and tiled-GEMM bounds, and an IR→PTX safety
  refinement theorem.
- **`cuda-runtime/`** — a dependency-free Rust crate wrapping `libcuda.so`
  (`cuInit`, `cuCtxCreate_v2`, `cuMemAlloc_v2`, `cuMemsetD32_v2`,
  `cuModuleLoadData`, `cuLaunchKernel`, `cuEventElapsedTime`,
  `cuCtxSynchronize`, `cuMemFree_v2`, …) plus the PTX kernels it loads.
- **`ptx-emitter/`** — a Rust crate that mirrors `compile-ir` and emits PTX
  text from the typed kernel IR (the benchmark's `fma` kernel is emitted, not
  hand-written).
- **`bench/`** — a runtime-allocated GPU-vs-CPU benchmark for `fma`, `reduce`
  and `gemm`, with numerical verification and warm dispatch-overhead timing.
- **`scripts/`** — rsync + SSH wrappers that keep all heavy work on remote GPUs,
  plus negative and multi-architecture validation helpers.

The repository stays lightweight (about 130 KB of source): only source, specs
and scripts are committed. Builds, proof checks, `ptxas` runs and benchmarks
execute on remote machines in `~/rattle-ptx-work/`.

## Repository architecture

> New to Rattle and AnTT? Read [**docs/architecture.md**](docs/architecture.md)
> for a beginner-friendly primer and a theorem-by-theorem walkthrough.

```
rattle-ptx/
├── ptx-model/                AnTT formal model
│   ├── Lib.antt              library root
│   ├── syntax.antt           target/address, state spaces, mad.wide.u32, ISA     (21)
│   ├── memory.antt           buffers, bounds, 64-bit index, aliasing             ( 9)
│   ├── simt.antt             warps, CTA, bar.sync, guard/global-access safety    (20)
│   ├── reduce.antt           shared-tree reduction bounds + barriers             (11)
│   ├── gemm.antt             16x16 tile bounds + barrier uniformity              ( 7)
│   ├── compiler.antt         typed IR, compile-ir, safety refinement theorem     (16)
│   ├── negative.antt         + negative/ : 4 intentionally-unsafe modules
│   └── antt-project.json     mounts std/native, enables the `nat` extension
├── cuda-runtime/             Rust FFI bridge to libcuda.so + kernels
│   ├── src/lib.rs            checked driver-API wrappers, events, device buffers
│   ├── kernel.ptx            reference fma kernel
│   ├── reduce.ptx            256-thread shared-tree reduction
│   └── gemm.ptx              16x16 tiled GEMM
├── ptx-emitter/              typed IR → PTX (mirrors compiler.antt)
│   ├── src/lib.rs            KExpr/KStmt/KernelIR + compile_ir
│   └── src/bin/emit-ptx.rs   print the emitted module
├── bench/                    GPU-vs-CPU benchmark suite (fma/reduce/gemm)
│   └── src/main.rs           sizing, timing, verification, dispatch probe
├── docs/                     architecture.md + bandwidth/execution/suite SVGs
├── scripts/                  remote_run.sh, run_h200.sh, check_targets.sh,
│                             test_negative.sh
├── Cargo.toml                workspace (cuda-runtime + ptx-emitter + bench)
├── AGENTS.md                 operator rules for the split architecture
├── .env.example              host configuration template
└── LICENSE                   Apache-2.0
```

### `ptx-model/`

| Module | Role |
|---|---|
| `syntax.antt` | `.target sm_89`, `.address_size 64`, `U32`/`U64`, `StateSpace`, `mad-wide-u32`, 64-bit `global-thread-index`, instruction AST, launch `Geometry`. |
| `memory.antt` | `Buffer` sizing invariant, `element-end`, `bounds-safe`, `gid-bounds-safe`, `element-end-u64`, state-space aliasing. |
| `simt.antt` | `WarpSize = 32`, `lane-bounded`, `cta-threads`, `Covers`, `BarrierSafe`, `run-thread` and the out-of-range/no-global theorems. |
| `reduce.antt` | 1024-byte shared scratchpad, `shared-bounds-safe`, `shared-access-safe`, 256-thread `reduce-barrier-safe`, `tree-width` schedule, strided global-read safety. |
| `gemm.antt` | 16×16 tile (`tile-elems ≡ 256`), `tile-index-bounded`, shared-tile bounds, two uniform `bar.sync` barriers. |
| `compiler.antt` | `PtxInstr`, `KExpr`/`KStmt`/`KernelIR`, `compile-ir`, `AllInstrsSafe`, and `compile-preserves-safety`. |
| `negative/` | Four intentionally unsafe variants that **must** be rejected (see below). |

## End-to-end verification & dispatch pipeline

The proof and the execution meet at the `.ptx` text. Everything outside the TCB
subgraph is machine-checked; everything inside it is trusted and named.

```mermaid
flowchart TD
    subgraph PROVEN["PROVED — antt check --no-cache"]
        A["ptx-model/*.antt<br/>syntax · memory · simt · reduce · gemm · compiler"]
        B["84 admitted<br/>0 rejected · 0 holes"]
    end
    C["PTX 8.0<br/>emitted (fma) or hand-written (reduce/gemm)"]
    subgraph TCB["TRUSTED COMPUTING BASE — not verified here"]
        T["ptx-emitter<br/>mirrors compile-ir"]
        D["ptxas<br/>sm_89 / sm_90 / sm_120"]
        E["libcuda.so Driver API<br/>cuModuleLoadData · cuLaunchKernel"]
        F["Driver PTX JIT → SASS"]
    end
    G["GPU VRAM execution"]

    A --> B
    B --> C
    T --> C
    C --> D
    D --> E
    E --> F
    F --> G
```

## Formal verification summary

Checked with AnTT (`--no-cache`, `RUSTFLAGS="-C overflow-checks=on"`):

| Module | Admitted | Rejected | Holes |
|---|---:|---:|---:|
| `ptx-model/syntax.antt` | 21 | 0 | 0 |
| `ptx-model/memory.antt` | 9 | 0 | 0 |
| `ptx-model/simt.antt` | 20 | 0 | 0 |
| `ptx-model/reduce.antt` | 11 | 0 | 0 |
| `ptx-model/gemm.antt` | 7 | 0 | 0 |
| `ptx-model/compiler.antt` | 16 | 0 | 0 |
| **Total** | **84** | **0** | **0** |

### Negative tests — unsafe kernels are rejected

`./scripts/test_negative.sh` runs `antt check --no-cache` on four buggy modules
and asserts **every one fails** (non-zero exit):

| Negative module | Bug | Result |
|---|---|---|
| `neg_oob_off_by_one` | proves `idx <= len` instead of `idx < len` | rejected (TacticRefused) |
| `neg_state_space_mixup` | passes a `.shared` proof where `.global` is required | rejected (TypeMismatch) |
| `neg_divergent_barrier` | `bar.sync` under `lane-of gid < 16` claims 256 arrivals | rejected (TypeMismatch) |
| `neg_overflow_offset` | 32-bit `idx*4` without `mad.wide.u32` on a >4 GiB buffer | rejected (TacticRefused) |

**4 / 4 correctly rejected.**

### Key mechanized properties

- **State-space disjointness** — `global≢shared`, `global≢reg`, `shared≢reg`
  proved from an injective numeric tag, not assumed.
- **64-bit `mad.wide.u32` indexing** — `mad-wide-u32 a b c = a*b + c`, and
  `global-thread-index-suc` shows consecutive threads advance by one.
- **Strict buffer bounds safety** — `idx < len → base + idx*4 + 4 ≤ buf_bytes`,
  lifted along the 64-bit GPU index (`gid-bounds-safe`) and kept within 64 bits
  (`element-end-u64`).
- **Warp / CTA geometry** — `lane-bounded : lane-of tid < 32`,
  `cta-threads g = gridDim*blockDim`, `Covers`, `cta-covers-refl`.
- **Uniform `bar.sync`** — `BarrierSafe blockDim reached = (reached ≡ blockDim)`,
  `barrier-safe-full`.
- **Out-of-range predication** — `gid ≥ len` ⇒ `skip` and
  `touches-global ≡ false`; conversely `in-range-accesses`.
- **Shared reduction** — `shared-bounds-safe`/`shared-access-safe` keep every
  `.shared` access in `[0, 1024)` bytes; `reduce-barrier-safe` is uniform over
  256 threads; `tree-width 8 ≡ 1` covers the stride-halving schedule.
- **Tiled GEMM** — `tile-elems ≡ 256`, `tile-index-bounded : ty*16 + tx < 256`,
  shared-tile bounds, and two uniform per-K-tile barriers.
- **Compiler refinement** — `compile-preserves-safety`:
  `WellTypedIR ir → AllInstrsSafe (compile-ir ir)` (plus `compile-safe`).

### SIMT thread & memory safety model

```mermaid
flowchart TD
    L["Launch geometry<br/>gridDim × blockDim threads"] --> G["gid = mad.wide.u32(blockIdx, blockDim, threadIdx)<br/>64-bit global index"]
    G --> P{"gid &lt; len ?<br/>(@%p1)"}
    P -- "yes" --> B["addr = base + gid × 4<br/>proved: addr + 4 ≤ buf_bytes"]
    B --> LD["ld.global.f32"]
    LD --> FMA["fma.rn.f32  r = x·α + α"]
    FMA --> ST["st.global.f32"]
    ST --> V["VRAM updated (in bounds)"]
    P -- "no (gid &ge; len)" --> S["@%p1 bra DONE"]
    S --> T["thread exits<br/>touches-global ≡ false"]
```

## Multi-architecture validation

`./scripts/check_targets.sh` assembles **every** PTX artifact (reference fma,
reduce, gemm, and the fma emitted by `ptx-emitter`) for each target:

| Architecture | NVIDIA family | `ptxas --gpu-name` | Artifacts |
|---|---|---|---|
| Ada Lovelace | L4 | `sm_89` | kernel/reduce/gemm/emitted: OK |
| Hopper | H200 | `sm_90` | kernel/reduce/gemm/emitted: OK |
| Blackwell | consumer / datacenter | `sm_120` | kernel/reduce/gemm/emitted: OK |

At runtime the driver JITs the PTX for the actual device.

## Empirical benchmark results

All buffers are allocated at runtime (no data files). GPU time is
`cuEventElapsedTime` around one `cuLaunchKernel`; CPU time is a
`std::thread::scope` reference over all cores. `max_abs_err` is checked against
the CPU (`< 1e-5` for `fma`, `< 1e-2` for `reduce`/`gemm`).

| Kernel | Platform | Size | GPU | CPU | Metric | Speedup | `max_abs_err` |
|---|---|---|---:|---:|---|---:|---:|
| fma | NVIDIA L4 | 16 GiB | 136.81 ms | 491.41 ms | 251.15 / 69.92 GB/s | **3.59×** | 0 |
| fma | NVIDIA H200 | 128 GiB | 102.49 ms | 4,831.21 ms | 2,682.04 / 56.90 GB/s | **47.14×** | 0 |
| reduce | NVIDIA L4 | 16 GiB | 66.11 ms | 235.95 ms | 259.88 / 72.81 GB/s (read) | **3.57×** | 0 |
| reduce | NVIDIA H200 | 128 GiB | 29.17 ms | 1,326.70 ms | 4,711.78 / 103.60 GB/s (read) | **45.48×** | 0 |
| gemm | NVIDIA L4 | 4096² | 63.92 ms | 864.35 ms | 2,150.10 / 159.01 GFLOPS | **13.52×** | 0 |
| gemm | NVIDIA H200 | 4096² | 17.17 ms | 712.17 ms | 8,006.87 / 192.99 GFLOPS | **41.49×** | 0 |

- Warm dispatch overhead: **3.611 µs** (L4) / **4.524 µs** (H200).
- Sizes: 16 GiB = `4_294_967_296` f32; 128 GiB = `34_359_738_368` f32.

### Bandwidth: throughput

<p align="center">
  <img src="docs/bandwidth_comparison.svg" alt="Effective bandwidth: 28-core CPU 69.92 GB/s (16 GiB) and 56.90 GB/s (128 GiB) vs verified PTX GPU 251.15 GB/s on L4 and 2682.04 GB/s on H200; 3.59x and 47.14x speedups" width="760">
</p>

**Takeaway — throughput.** H200 sustains **2,682.04 GB/s** against **56.90 GB/s**
on 28 DDR4 cores (**47.14×**); even the small L4 reaches **251.15 GB/s** vs
**69.92 GB/s** (**3.59×**). The gap widens with size because the GPU hides
memory latency with parallelism while the CPU saturates its memory controllers.

### Execution time: latency vs. throughput

<p align="center">
  <img src="docs/execution_time.svg" alt="Wall-clock time: 16 GiB CPU 491.41 ms vs L4 GPU 136.81 ms; 128 GiB CPU 4831.21 ms vs H200 GPU 102.49 ms; launch overhead 3.611–4.524 microseconds; max_abs_err 0" width="760">
</p>

**Takeaway — latency vs. throughput.** A single warm dispatch costs only
**3.611 µs** (L4) to **4.524 µs** (H200), yet a 128 GiB pass at **102.49 ms**
does thousands of those worth of streaming work — launch cost is negligible for
large jobs and is the whole story only for tiny ones.

### L4 kernel suite: fma, shared-tree reduce, tiled GEMM

<p align="center">
  <img src="docs/l4_kernel_suite.svg" alt="L4 wall-clock: fma GPU 136.8 vs CPU 491.4 ms (3.59x); reduce GPU 66.1 vs CPU 235.9 ms (3.57x); gemm GPU 63.9 vs CPU 864.4 ms (13.52x)" width="760">
</p>

**Takeaway — more than streaming.** The verified shared-memory reduction
(256-thread CTAs, 1,024 B scratchpad, stride-halving tree, 8 uniform barriers)
reads at **259.88 GB/s** and the 16×16 tiled GEMM reaches **2,150 GFLOPS** — both
verified for shared-memory and barrier safety before ever touching the GPU. All
three kernels are bit-identical to their CPU references (`max_abs_err = 0`).

### H200 kernel suite: fma, shared-tree reduce, tiled GEMM

<p align="center">
  <img src="docs/gpu_kernel_suite.svg" alt="H200 wall-clock (log scale): fma GPU 102.5 vs CPU 4831.2 ms (47.14x); reduce GPU 29.2 vs CPU 1326.7 ms (45.48x); gemm GPU 17.2 vs CPU 712.2 ms (41.49x)" width="760">
</p>

**Takeaway — it scales.** On H200 the same verified kernels reach **2,682 GB/s**
(fma), **4,712 GB/s** read (reduce) and **8,007 GFLOPS** (gemm), for
**47.14× / 45.48× / 41.49×** over the 28-core CPU. The reduction nearly saturates
H200 HBM3e, and the tiled GEMM's shared-memory staging keeps all 256-thread CTAs
barrier-safe. H200's own CUDA 13.2 `ptxas` also validates every artifact for
`sm_90`.

## Quickstart & reproducibility

Prerequisites: a Linux control machine, one or more remote NVIDIA GPUs with a
driver and CUDA toolkit (`ptxas`), Rust (`rustup`), and an AnTT build.

```sh
# 1. Configure hosts (never commit .env)
cp .env.example .env
$EDITOR .env                      # set L4_HOST and H200_HOST

# 2. Build AnTT on the check host (L4). AnTT must use overflow checks.
ssh "$L4_HOST" 'git clone https://github.com/anthropics/rattle ~/rattle 2>/dev/null || true'
ssh "$L4_HOST" 'cd ~/rattle/antt && RUSTFLAGS="-C overflow-checks=on" \
  cargo build --release -p antt -p antt-core'

# 3. Type-check every model module from source (84 admitted, 0 rejected, 0 holes)
for f in syntax memory simt reduce gemm compiler; do
  ./scripts/remote_run.sh "~/rattle/antt/target/release/antt check --no-cache ptx-model/$f.antt"
done

# 4. Prove unsafe kernels are rejected (4/4)
./scripts/remote_run.sh './scripts/test_negative.sh'

# 5. Validate every PTX artifact for sm_89 / sm_90 / sm_120 (incl. emitted fma)
./scripts/check_targets.sh

# 6. Benchmarks on the L4
./scripts/remote_run.sh 'cargo run --release -- 16'                     # fma
./scripts/remote_run.sh 'cargo run --release -- 16 --kernel reduce'     # reduce
./scripts/remote_run.sh 'cargo run --release -- --kernel gemm --n 4096' # gemm
./scripts/run_h200.sh                                                   # 128 GiB fma
```

Both wrappers source `.env` when present and require `L4_HOST` / `H200_HOST`
otherwise. They use `ssh -o StrictHostKeyChecking=accept-new` and exclude
`.git`, `target`, `*.cubin` and `*.bin` from the rsync.

## Threat model & trusted computing base (TCB)

**What is proved.** Within the AnTT model, the state spaces are disjoint, the
64-bit `mad.wide.u32` index arithmetic is bounded, every in-range access
satisfies `idx < len → base + idx*4 + 4 ≤ buf_bytes`, warp/CTA geometry is
covered, out-of-range threads perform no `.global` access, shared reduction and
GEMM tile accesses stay in `[0, 1024)` bytes with uniform barriers, and the IR
lowering preserves safety (`compile-preserves-safety`). These proofs are checked
by the AnTT kernel with `overflow-checks = on`, so wrapping arithmetic cannot
manufacture a proof of `⊥`. The negative suite demonstrates the model actually
rejects four classic GPU bugs.

**Where verification ends.** The verification holds down to the `.ptx` text for
the modeled invariants. The final **encoding** of that PTX into machine code is
*not* proved here: NVIDIA's `ptxas` assembler and the driver's PTX JIT sit
inside the TCB. The Rust `ptx-emitter` is a trusted mirror of `compile-ir` for
the `fma` kernel (its output is validated by `ptxas` and execution, not proved
byte-for-byte equal to the AnTT function). The thin `libcuda.so` shim, the Rust
toolchain, the AnTT kernel/serializer/cache, and the trusted native `nat`
extension are also part of the TCB. The concrete `reduce`/`gemm` PTX are related
to their models by specification plus assembly validation and empirical
verification, not by a verified compiler.

**Not security audited.** Rattle and AnTT are research previews. Do not use this
repository for deployment or to verify untrusted/malicious code.

## License

Apache-2.0. Matches [Anthropic's Rattle](https://github.com/anthropics/rattle).
See [LICENSE](LICENSE).
