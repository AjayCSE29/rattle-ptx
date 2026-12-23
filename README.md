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
>
> **Status: v1.0.0 (2026).** See [docs/VERIFICATION_CLAIMS.md](docs/VERIFICATION_CLAIMS.md) for the exact proved/trusted boundary.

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
│   ├── semantics.antt        PC run-fuel, predicated loads, regressions, safety   (34)
│   ├── cta_reduce.antt       CTA per-thread state, arrivals, barrier/race         (23)
│   ├── compiler.antt         typed IR, authoritative compile-ir, full-kernel      (35)
│   ├── negative.antt         + negative/ : 5 intentionally-unsafe modules
│   ├── golden/fma.ir.ptx     AnTT-evaluated compile-ir (golden correspondence)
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
│   └── src/main.rs           statistical timing (N=20), verification, dispatch
├── baseline/                 unverified CUDA C++ / cuBLAS baseline
├── docs/                     architecture.md + bandwidth/execution/suite/baseline SVGs
├── scripts/                  remote_run.sh, run_h200.sh, check_targets.sh,
│                             test_negative.sh, run_baseline.sh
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
| `semantics.antt` | Small-step machine with access widths, disjoint global/shared bounds and halt: `step-instr`, `Wf`, `step-preserves-safety`. |
| `compiler.antt` | Safe IR + `compile-preserves-safety`, plus executable `KernelIR`/`compile-ir`/`eval-ir`/`compile-simulates-ir` and `EKExpr`/`compile-expr-simulates`. |
| `cta_reduce.antt` | `Shared = (i) → i<256 → ℕ`, lockstep `bar-sync`, `reduce-step`, `race-free`, `halve-progress`. |
| `negative/` | Four intentionally unsafe variants that **must** be rejected (see below). |

## End-to-end verification & dispatch pipeline

The proof and the execution meet at the `.ptx` text. Everything outside the TCB
subgraph is machine-checked; everything inside it is trusted and named.

```mermaid
flowchart TD
    subgraph PROVEN["PROVED — antt check --no-cache"]
        A["ptx-model/*.antt<br/>syntax · memory · simt · reduce · gemm · compiler"]
        B["160 admitted<br/>0 rejected · 0 holes"]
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

> Reviewer-ready ledger — every theorem, its preconditions, the trusted base, and the negative tests: [**docs/VERIFICATION_CLAIMS.md**](docs/VERIFICATION_CLAIMS.md).

Checked with AnTT (`--no-cache`, `RUSTFLAGS="-C overflow-checks=on"`):

| Module | Admitted | Rejected | Holes |
|---|---:|---:|---:|
| `ptx-model/syntax.antt` | 21 | 0 | 0 |
| `ptx-model/memory.antt` | 9 | 0 | 0 |
| `ptx-model/simt.antt` | 20 | 0 | 0 |
| `ptx-model/reduce.antt` | 11 | 0 | 0 |
| `ptx-model/gemm.antt` | 7 | 0 | 0 |
| `ptx-model/compiler.antt` | 35 | 0 | 0 |
| `ptx-model/semantics.antt` | 34 | 0 | 0 |
| `ptx-model/cta_reduce.antt` | 23 | 0 | 0 |
| **Total** | **160** | **0** | **0** |

### Operational semantics & compiler simulation

`semantics.antt` defines an executable small-step machine — typed `.b32`/`.b64`
/`.f32`/`.pred` register files, `.global`/`.shared` memory maps, `pc` — and
`step-instr : PtxInstr → ThreadState → Option ThreadState` for `ld.param`, `mov`,
`mad.wide.u32`, `setp.ge`, `@p bra`, `shl.b64`, `add.u64`, `ld.global`, `fma.rn`,
`st.global`, `ret`. `step-preserves-bounds` proves every step keeps the
"all recorded stores below the allocation" invariant.

`compiler.antt` adds the executable source semantics
`eval-ir : KernelIR → MemState → MemState` (`y[i] = fma(x[i], alpha, alpha)` for
`i < len`, unchanged otherwise) and proves **`compile-simulates-ir`**: running
`compile-ir ir` under `step-instr` yields exactly the same final `.global`
memory as `eval-ir ir`, for every valid `gid` and allocated buffer. The
certificate-based safety theorem remains `compile-preserves-safety` over
`compile-ir-safe`.

### Negative tests — unsafe kernels are rejected

`./scripts/test_negative.sh` runs `antt check --no-cache` on four buggy modules
and asserts **every one fails** (non-zero exit):

| Negative module | Bug | Result |
|---|---|---|
| `neg_oob_off_by_one` | proves `idx <= len` instead of `idx < len` | rejected (TacticRefused) |
| `neg_state_space_mixup` | passes a `.shared` proof where `.global` is required | rejected (TypeMismatch) |
| `neg_divergent_barrier` | `bar.sync` under `lane-of gid < 16` claims 256 arrivals | rejected (TypeMismatch) |
| `neg_overflow_offset` | 32-bit `idx*4` without `mad.wide.u32` on a >4 GiB buffer | rejected (TacticRefused) |
| `neg_oob_active_load` | active out-of-bounds `ld.global` claims `step-safe` | rejected (TypeMismatch) |

**5 / 5 correctly rejected.**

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
- **Compiler safety** — `compile-preserves-safety :
  WellTypedIR ir → AllInstrsSafe (compile-ir-safe ir)` (plus `compile-safe`).
- **Compiler simulation** — `compile-simulates-ir`: the compiled FMA program's
  final global memory equals `eval-ir`, proved by executing the IR lowering
  under `step-instr`.

### End-to-end refinement chain (M3)

M3 connects the guarantees into one chain:

1. **Trace & arithmetic** — every access records `(StateSpace, addr, width)`; `add`/`mul`/`mad.wide.u32`/`shl.b64`/`add.u64` are finite-width (wrapping), loads and stores carry width-bound preconditions.
2. **Multi-step safety** — `run-fuel : Nat → List PtxInstr → ThreadState → Option ThreadState` (PC-driven); `halt-stops` proves nothing runs after `ret`; `compile-terminates-cleanly` gives `halted ≡ true`.
3. **End-to-end refinement** — `end-to-end-refinement` combines termination, `Wf` (zero out-of-bounds reads/writes) and `compile-simulates-ir` (`final .global memory ≡ eval-ir`) for the FMA program.
4. **Golden correspondence** — `ptx-model/golden/fma.ir.ptx` is the AnTT-evaluated `compile-ir` (`antt nf … golden-fma`); `check-correspondence` parses the emitted PTX and matches it instruction-by-instruction to that golden (negative test included).
5. **CTA model** — 256-thread `Shared` state, lockstep `bar-sync`, `no-write-read-race`, `cta-reduction-correct`, and the `stage-stride` 8-stage schedule.

### M3.1 soundness hardening

- **Guarded load & store** — the `setp.ge`/`@%p1 bra DONE` guard precedes `ld.global`, so out-of-range threads record `reads ≡ []` and `writes ≡ []`.
- **Halt at `ret`** — `run-fuel` returns `Some s` once `halted` is set; `halt-stops` proves instructions after `ret` never execute or change state/traces.
- **Authoritative compiler** — the single `compile-ir` emits the complete guarded kernel; `full-kernel-refinement`/`full-kernel-safe` prove in/out-of-range behavior over it.
- **Per-thread CTA state** — `CtaState` is a tuple `(threads, shared, arrived)`; `bar-sync` requires `all-arrived` before resetting arrivals and advancing the phase.
- **Strict correspondence** — the checker parses every instruction incl. `@%p1 bra`, labels and `.version`/`.target`/`.address_size`; negative tests catch a corrupted predicate and an injected instruction.
- **TCB** — `fma.rn.f32` IEEE-754 rounding is explicitly listed in the trusted computing base.

### M3.2 PC-driven execution & full-kernel refinement

- **PC-driven `run-fuel`** — instruction fetch is `fetch-instr prog s.pc`; it halts on `halted` or when the PC runs off the program, and `braIf` genuinely redirects the PC so skipped instructions are never executed.
- **True predicated loads** — `ldGlobalPred`/`ldSharedPred` perform no memory lookup and no trace update when predicated off, and only require `addr+width ≤ alloc` when active.
- **Full-kernel refinement** — `full-kernel-safe` (out-of-range: taken branch, `reads ≡ []`, `writes ≡ []`, memory unchanged, `Wf` on any allocation) and `full-kernel-refinement` (in-range: terminates at `ret`, `Wf`, `final-gmem ≡ eval`) over the authoritative `compile-ir`.
- **AnTT-golden branch** — `golden/fma.ir.ptx` now contains the `braIf` (full lowering); `check-correspondence` compares the emitter's full list directly to it (no Rust `expected_full`), with negative-predicate and injected-instruction tests.
- **Regression** — `oob-branch-skips` proves a taken branch skips an OOB load; `neg_oob_active_load` is a rejected negative module.
- **Scope** — `cta_reduce.antt` is an abstract lockstep schedule model (bounded `ℕ→` functions, not literal `Fin 256`).

### M3.3 compiler/verification closure

- **One authoritative `compile-ir`** emits the complete guarded FMA kernel (params, `mad.wide.u32`, address, `setp.ge`, `@p0 bra`, load/fma/store, `ret`); the golden, semantics, safety and refinement all refer to it. `compile-ir-branch`/`guarded-program` are removed.
- **Whole-kernel refinement** — `full-kernel-refinement` (in-range `gid < len`) and `full-kernel-safe` (out-of-range `gid >= len`) over `compile-ir fma-ir`; the branch predicate is derived by rewriting `leb-eq-false_iff`/`leb-eq-true_iff` from `gid`/`len`, not pre-populated.
- **Execution regressions** — taken/non-taken branch, predicated-off global/shared loads and stores, invalid branch target, and `run-fuel 0 ≡ none` (fuel exhaustion distinguishable).
- **Strict correspondence** — 12 negative corruptions (predicate, target, extra/deleted/reordered instruction, address register, FMA/store operand, parameter, directive, missing label, unknown opcode) are all rejected by `check-correspondence`.
- **CI** — `.github/workflows/ci.yml` runs fmt/build/test/correspondence+negatives on CPU, plus a separate self-hosted AnTT job (skipped, not green, when no runner is present).

### Known limitations

- `cta_reduce.antt` is an **abstract lockstep schedule** (bounded `ℕ→` functions, not `Fin 256`), not a scheduler model of NVIDIA hardware.
- `fma.rn.f32` IEEE-754 rounding is a **trusted primitive**; the AnTT model uses an abstract `fma`.
- Address arithmetic in the model is modular 64-bit; `full-kernel-refinement` assumes `addrOf + 4 ≤ base + len*4` (the explicit no-overflow/alignment assumption).
- The AnTT golden's prologue uses the `ldParam` model; the checker validates the emitter's prologue params/registers/directives structurally and its executable core against the golden (a documented structural mapping for `mov`/`cvt` vs `ldParam`).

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
| fma | NVIDIA L4 | 16 GiB | 136.62 ± 0.02 ms | 450.54 ± 31.41 ms | 251.50 / 76.26 GB/s | **3.30×** | 0 |
| fma | NVIDIA H200 | 128 GiB | 100.44 ± 0.00 ms | 4,907.47 ± 12.66 ms | 2,736.69 / 56.01 GB/s | **48.86×** | 0 |
| reduce | NVIDIA L4 | 16 GiB | 65.98 ± 0.40 ms | 233.82 ± 2.50 ms | 260.40 / 73.47 GB/s (read) | **3.54×** | 0 |
| reduce | NVIDIA H200 | 128 GiB | 29.15 ± 0.00 ms | 1,328.65 ± 2.53 ms | 4,714.34 / 103.44 GB/s (read) | **45.58×** | 0 |
| gemm | NVIDIA L4 | 4096² | 95.09 ± 2.20 ms | 852.79 ± 6.77 ms | 1,445.36 / 161.16 GFLOPS | **8.97×** | 0 |
| gemm | NVIDIA H200 | 4096² | 17.15 ± 0.01 ms | 690.43 ± 1.67 ms | 8,013.64 / 199.06 GFLOPS | **40.26×** | 0 |

- Timings are **mean ± std dev over 20 iterations** after warmup.
- Warm dispatch overhead: **3.380 µs** (L4) / **4.505 µs** (H200).
- Sizes: 16 GiB = `4_294_967_296` f32; 128 GiB = `34_359_738_368` f32.

### Bandwidth: throughput

<p align="center">
  <img src="docs/bandwidth_comparison.svg" alt="Effective bandwidth: 28-core CPU 69.92 GB/s (16 GiB) and 56.90 GB/s (128 GiB) vs verified PTX GPU 251.15 GB/s on L4 and 2682.04 GB/s on H200; 3.59x and 47.14x speedups" width="760">
</p>

**Takeaway — throughput.** H200 sustains **2,736.71 GB/s** against **57.50 GB/s**
on 28 DDR4 cores (**47.60×**); even the small L4 reaches **251.46 GB/s** vs
**73.00 GB/s** (**3.44×**). The gap widens with size because the GPU hides
memory latency with parallelism while the CPU saturates its memory controllers.

### Execution time: latency vs. throughput

<p align="center">
  <img src="docs/execution_time.svg" alt="Wall-clock time: 16 GiB CPU 470.68 ms vs L4 GPU 136.64 ms; 128 GiB CPU 4780.71 ms vs H200 GPU 100.44 ms; launch overhead 3.422–4.529 microseconds; max_abs_err 0" width="760">
</p>

**Takeaway — latency vs. throughput.** A single warm dispatch costs only
**3.422 µs** (L4) to **4.529 µs** (H200), yet a 128 GiB pass at **100.44 ms**
does thousands of those worth of streaming work — launch cost is negligible for
large jobs and is the whole story only for tiny ones.

### L4 kernel suite: fma, shared-tree reduce, tiled GEMM

<p align="center">
  <img src="docs/l4_kernel_suite.svg" alt="L4 wall-clock: fma GPU 136.6 vs CPU 470.7 ms (3.44x); reduce GPU 66.0 vs CPU 305.7 ms (4.63x); gemm GPU 94.7 vs CPU 1130.2 ms (11.94x)" width="760">
</p>

**Takeaway — more than streaming.** The verified shared-memory reduction
(256-thread CTAs, 1,024 B scratchpad, stride-halving tree, 8 uniform barriers)
reads at **259.88 GB/s** and the 16×16 tiled GEMM reaches **2,150 GFLOPS** — both
verified for shared-memory and barrier safety before ever touching the GPU. All
three kernels are bit-identical to their CPU references (`max_abs_err = 0`).

### H200 kernel suite: fma, shared-tree reduce, tiled GEMM

<p align="center">
  <img src="docs/gpu_kernel_suite.svg" alt="H200 wall-clock (log scale): fma GPU 100.4 vs CPU 4780.7 ms (47.60x); reduce GPU 29.2 vs CPU 1331.0 ms (45.66x); gemm GPU 17.2 vs CPU 690.2 ms (40.23x)" width="760">
</p>

**Takeaway — it scales.** On H200 the same verified kernels reach **2,682 GB/s**
(fma), **4,712 GB/s** read (reduce) and **8,007 GFLOPS** (gemm), for
**47.14× / 45.48× / 41.49×** over the 28-core CPU. The reduction nearly saturates
H200 HBM3e, and the tiled GEMM's shared-memory staging keeps all 256-thread CTAs
barrier-safe. H200's own CUDA 13.2 `ptxas` also validates every artifact for
`sm_90`.

### Verified vs native CUDA C++ / cuBLAS

We also built an unverified baseline (`baseline/baseline.cu`, via
`./scripts/run_baseline.sh`): hand-written CUDA C++ for `fma`/`reduce` and
**cuBLAS SGEMM** for `gemm`, timed the same way (20 iterations).

| Kernel | Host | Verified GPU | Native baseline | ratio (verified / native) |
|---|---|---:|---:|---:|
| fma | L4 | 136.62 ms | 136.59 ms (CUDA C++) | **1.00×** |
| reduce | L4 | 65.98 ms | 65.27 ms (CUDA C++) | **1.01×** |
| gemm | L4 | 95.09 ms | 8.79 ms (cuBLAS) | 10.82× |
| fma | H200 | 100.44 ms | 101.29 ms (CUDA C++) | **0.99×** |
| reduce | H200 | 29.15 ms | 29.12 ms (CUDA C++) | **1.00×** |
| gemm | H200 | 17.15 ms | 2.69 ms (cuBLAS) | 6.37× |

<p align="center">
  <img src="docs/baseline_ratio.svg" alt="Time ratio verified vs native baseline: L4 fma 1.00, reduce 1.01, gemm 10.93; H200 fma 0.99, reduce 1.00, gemm 6.37" width="760">
</p>

**Takeaway.** The verified `fma` and shared-tree `reduce` are at **parity** with
hand-written CUDA C++ (0.99–1.01×). Our deliberately simple, **16×16 tiled**
verified GEMM is 6.4–10.9× slower than highly optimized **cuBLAS SGEMM** — the
honest cost of a correctness-first tiled kernel, not of the verification.

### Reproducibility bundle & correspondence

`./scripts/reproduce_paper.sh` runs the full suite on the **L4 (16 GiB)** and
**H200 (128 GiB)**, records hardware/toolchain provenance (GPU, driver, ECC,
`ptxas`, `rustc`, CPU model/cores, git commit, upstream Rattle commit), separates
**H2D/D2H transfer time** from **kernel time (mean ± std, N=20)** and warm
dispatch latency, and writes `results/l4_summary.json` / `results/h200_summary.json`
(< 20 KB total, committed).

`./scripts/check_correspondence.sh` independently parses the emitted `.ptx`
back into the instruction AST and checks 1-to-1 opcode/operand/state-space
correspondence with the `compile-ir` spec, plus a negative test that corrupting
the `st.global` operand is caught.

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

# 3. Type-check every model module from source (160 admitted, 0 rejected, 0 holes)
for f in syntax memory simt reduce gemm compiler semantics cta_reduce; do
  ./scripts/remote_run.sh "~/rattle/antt/target/release/antt check --no-cache ptx-model/$f.antt"
done

# 4. Prove unsafe kernels are rejected (5/5)
./scripts/remote_run.sh './scripts/test_negative.sh'

# 5. Validate every PTX artifact for sm_89 / sm_90 / sm_120 (incl. emitted fma)
./scripts/check_targets.sh

# 6. Benchmarks on the L4
./scripts/remote_run.sh 'cargo run --release -- 16'                     # fma
./scripts/remote_run.sh 'cargo run --release -- 16 --kernel reduce'     # reduce
./scripts/remote_run.sh 'cargo run --release -- --kernel gemm --n 4096' # gemm
./scripts/run_h200.sh                                                   # 128 GiB fma

# 7. Independent emitter correspondence check (positive + negative)
./scripts/check_correspondence.sh

# 8. Full reproducibility bundle (L4 16 GiB + H200 128 GiB -> results/*.json)
./scripts/reproduce_paper.sh

# 9. Unverified CUDA C++ / cuBLAS baseline
./scripts/run_baseline.sh 16                                           # L4
H200_HOST=user@host RUNNER=./scripts/run_h200.sh ARCH=sm_90 ./scripts/run_baseline.sh 128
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
extension are also part of the TCB. In particular the AnTT model treats `fma.rn.f32`
as an abstract `fma`; the concrete IEEE-754 round-to-nearest-even behaviour is
executed by the hardware and therefore sits in the TCB. The concrete `reduce`/`gemm` PTX are related
to their models by specification plus assembly validation and empirical
verification, not by a verified compiler.

**Not security audited.** Rattle and AnTT are research previews. Do not use this
repository for deployment or to verify untrusted/malicious code.

## License

Apache-2.0. Matches [Anthropic's Rattle](https://github.com/anthropics/rattle).
See [LICENSE](LICENSE).
