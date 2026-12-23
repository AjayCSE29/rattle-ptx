# Verification Claims — Rattle-PTX v1.0.0

Reviewer-ready ledger of what is **mechanically proved**, **tested**, **trusted**,
and **not claimed** for commit `v1.0.0` of `AjayCSE29/rattle-ptx`.

Reproduce the formal checker with:

```sh
for f in syntax memory simt reduce gemm compiler semantics cta_reduce; do
  ~/rattle/antt/target/release/antt check --no-cache ptx-model/$f.antt
done                       # 160 admitted, 0 rejected, 0 holes
./scripts/remote_run.sh './scripts/test_negative.sh'      # 5/5 rejected
./scripts/check_correspondence.sh                        # golden + 12 negatives
```

AnTT performs checked arithmetic, so it must be built with `overflow-checks = on`.

---

## 1. AnTT formal model — 160 declarations, 0 rejected, 0 holes

| Module | # | Key proved theorems | Preconditions / scope |
|---|---:|---|---|
| `syntax.antt` | 21 | `global≠shared`, `global≠reg`, `shared≠reg`, `mad-wide-u32-eq`, `global-thread-index-suc` | Definitions. Target `sm_89`, `.address_size 64`. |
| `memory.antt` | 9 | `bounds-safe : idx<len → base+idx*4+4 ≤ buf_bytes`, `gid-bounds-safe`, `element-end-u64`, `*-apart` aliasing | `Buffer` invariant `base+len*4 ≤ buf_bytes` and `buf_bytes < 2^64`. |
| `simt.antt` | 20 | `lane-bounded`, `Covers`, `barrier-safe-full`, `out-of-range-skips`, `out-of-range-no-global`, `in-range-accesses` | 32-wide warps; guard `gid < len`. |
| `reduce.antt` | 11 | `shared-bounds-safe`, `shared-access-safe`, `reduce-barrier-safe`, `tree-width-8 ≡ 1`, `reduce-global-safe` | 256 threads, 1024-byte scratchpad, 8 tree levels. |
| `gemm.antt` | 7 | `tile-elems ≡ 256`, `tile-index-bounded : ty*16+tx < 256`, `gemm-shared-bounds`, two `BarrierSafe 256 256` | 16×16 tiles; two barriers per K-tile. |
| `semantics.antt` | 34 | `step-preserves-safety`, `halt-stops`, `oob-branch-skips`, `branch-taken-skips`, `branch-not-taken-loads`, `predicated-off-load`, `predicated-off-shared-load`, `predicated-off-store`, `fuel-exhausted`, `invalid-target-stops` | `step-safe` requires `addr+width ≤ alloc` for each **active** access; PC-driven `run-fuel`. |
| `cta_reduce.antt` | 23 | `barrier-requires-all`, `barrier-advances`, `barrier-resets`, `race-free`, `cta-reduction-correct`, `halve-progress`, `stage-stride` | **Abstract lockstep schedule** (`ℕ→` vectors, not `Fin 256`); no hardware scheduler. |
| `compiler.antt` | 35 | `compile-preserves-safety`, `compile-ir` (authoritative guarded kernel), `compile-simulates-ir`, `compile-terminates-cleanly`, `full-kernel-refinement`, `full-kernel-safe`, `compile-expr-simulates`, `golden-fma` | See below. |

`compiler.antt` preconditions:

- `compile-preserves-safety : WellTypedIR ir → AllInstrsSafe (compile-ir-safe ir)` (certificate-carrying safe IR).
- `compile-simulates-ir` / `compile-terminates-cleanly` — in-range `gidOf ms < ms.len`, over `run-fuel (compile-ir fma-ir)`.
- `full-kernel-refinement` — in-range `gidOf ms < ms.len` **and** `addrOf ms + 4 ≤ ms.base + ms.len*4` (explicit no-overflow/alignment assumption); concludes `halted ≡ true`, `WfOpt`, `final-gmem ≡ eval-ir`.
- `full-kernel-safe` — out-of-range `ms.len ≤ gidOf ms`; concludes `halted ≡ true`, `WfOpt`, `reads ≡ []`, `writes ≡ []`, `final-gmem ≡ eval-ir` (unchanged memory). The branch predicate is derived from `gid`/`len` with `leb-eq-false_iff`/`leb-eq-true_iff`, not supplied.
- `compile-expr-simulates` — the benchmark FMA expression tree (register layout `0/2/7`).

---

## 2. Trusted computing base (TCB)

**Proved in AnTT:** the eight modules above (160 declarations) — state-space
disjointness, bounds/64-bit indexing, warp/CTA coverage, barriers, reduction and
tiling bounds, the small-step interpreter and its safety/termination regressions,
abstract CTA lockstep facts, IR safety and the FMA refinement/refinement-with-guard.

**Trusted (not proved here):**

| Trusted component | Why |
|---|---|
| AnTT kernel + elaborator/serializer/cache | checks the proof terms |
| AnTT native `nat` extension | computes numerals used by `omega`/`grind` |
| Rust toolchain building AnTT / the crates | builds the tools |
| **NVIDIA `ptxas`** | encodes `.ptx` into machine code |
| **NVIDIA driver PTX JIT** | compiles the committed PTX for the device |
| **`libcuda.so`** + the `cuda-runtime` shim | performs allocation, loads, launches, copies |
| **IEEE-754 `fma.rn.f32` rounding** | the AnTT `fma` is abstract; hardware rounding is trusted |
| **Abstract `cta_reduce` lockstep schedule** | a model, not a hardware/scheduler proof |
| Rust `ptx-emitter` | output is checked against the golden, not proved equal |
| Address-overflow/alignment assumption | `full-kernel-refinement` assumes `addrOf+4 ≤ base+len*4` |

---

## 3. Negative testing

**AnTT negative modules (5/5 rejected):** `neg_oob_off_by_one`,
`neg_state_space_mixup`, `neg_divergent_barrier`, `neg_overflow_offset`,
`neg_oob_active_load`.

**PTX correspondence corruptions (12/12 caught):** incorrect branch predicate,
incorrect branch target, extra instruction, deleted instruction, reordered
instructions, wrong address register, wrong FMA operand, wrong store operand,
wrong parameter declaration, wrong module directive, missing label, unknown
opcode. `check-correspondence` parses the complete PTX (directives, declarations,
labels, instructions; unknown opcodes and operand-count errors fail closed) and
matches the executable core, including the `@%p0 bra` target, against the
AnTT-evaluated `ptx-model/golden/fma.ir.ptx`.

---

## 4. What is **not** claimed

- **GPU/hardware execution is not verified.** The Rust runtime, `ptxas`, the
  driver JIT and `libcuda.so` are trusted; benchmarks are empirical, not proofs.
- **CTA concurrency is not scheduled.** `cta_reduce.antt` is an abstract lockstep
  model; it does not establish real NVIDIA scheduling, memory visibility or
  divergence behaviour.
- **Arithmetic is not a bitvector formalization.** The model uses modular `ℕ`
  (`%`); the `.b32`/`.b64` wrapping is modeled by `% 2^32`/`% 2^64`, not
  `BitVec`, and address-overflow is the explicit assumption above.
- **Floating point is abstract.** `fma.rn.f32` is a trusted primitive; IEEE-754
  round-to-nearest-even is not mechanized.
- **Prologue correspondence is structural.** The AnTT golden uses the `ldParam`
  model while the emitter uses `mov.u32`/`cvt.u64.u32`/`ld.param`; the checker
  validates the emitter's parameter signature, register references and directives
  structurally and matches the executable core (from `madWide` to `ret`) to the
  golden. It is not a literal 1-to-1 of the special-register prologue.
- **`compile-expr-simulates`** covers the FMA expression tree, not arbitrary IR.

The runtime additionally pins a deterministic FNV-1a 64 digest of the emitted
PTX (`ptx-emitter::fma_kernel_digest` = `0x4bd10e232fa20779`) and
`cuda-runtime::load_module_checked` refuses to load bytes whose digest differs,
so the loaded artifact is exactly the correspondence-checked one.
