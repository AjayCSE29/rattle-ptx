# Architecture: from Rattle & AnTT to a verified GPU kernel

This document is a beginner-friendly tour of **what** Rattle and AnTT are,
**why** upstream Rattle stops at the CPU, and **how** `rattle-ptx` extends the
same proof discipline to an NVIDIA GPU by verifying a PTX 8.0 kernel model and
pairing it with a deliberately tiny `libcuda.so` launch bridge.

If you only read one paragraph: *`rattle-ptx` proves the memory-safety and
indexing invariants of a GPU kernel down to `.ptx` assembly, then runs that same
kernel on real hardware and measures the speedup. The proofs are checked by a
small kernel; the pieces we cannot or do not prove (the assembler, the driver,
the launch shim) are named explicitly as the trusted computing base.*

---

## 1. The 30-second version

| Piece | What it is | Where |
|---|---|---|
| **Rattle** | A Rust-like, dependently typed systems language with end-to-end verification. | upstream Anthropic project |
| **AnTT** | The cubical, dependent-type **proof assistant** in which Rattle's contracts and proofs are written. | upstream Anthropic project |
| **`ptx-model/`** | An AnTT model of the PTX 8.0 invariants we care about. **160 admitted declarations, 0 rejected, 0 holes**, plus a negative suite that rejects 5/5 unsafe kernels. | this repo |
| **`cuda-runtime/`** | A thin, checked Rust bridge to `libcuda.so`, plus the PTX kernels it loads (`fma`, `reduce`, `gemm`). | this repo |
| **`ptx-emitter/`** | Typed IR → PTX emitter mirroring `compile-ir`. | this repo |
| **`bench/`** | GPU-vs-CPU benchmark suite (`fma`/`reduce`/`gemm`) with numerical verification. | this repo |

Verification happens on a proof checker; execution happens on a GPU. The two are
connected by the `.ptx` text, which is both the thing we reason about and the
thing the driver compiles and runs.

---

## 2. What is Rattle?

[Rattle](https://github.com/anthropics/rattle) (released by Anthropic in
December 2026) is a research language that aims to make **end-to-end**
verification practical for systems software:

- Programs are written in a Rust-like surface syntax `.rt` files.
- Functions carry `requires` / `ensures` **contracts**, written in AnTT.
- The compiler lowers the program to an IR (MIR), then to **x86-64 Linux
  executables** through a *verified* backend.
- A function's contracts become proof obligations, and the backends prove that
  they preserve the program's semantics.

Crucially, Rattle's guarantees are not "the frontend type-checked" — they are
"the emitted machine code refines the specification", with the proof chain
mechanized and checked by a small kernel.

## 3. What is AnTT?

**AnTT** is the proof assistant underneath Rattle. It is a dependently typed,
**Cartesian cubical** type theory — Agda-like surface syntax, paths and
higher-dimensional structure for equality, and a **minimal trusted kernel** that
re-checks every term an elaborator produces.

Things worth knowing as a newcomer:

- **Everything is a term; proofs are programs.** There are no tactic scripts.
  `omega`, `grind`, `rw`, `simp` are terms that stand where a proof is expected.
- **Definitions are opaque by default.** A definition does not compute for its
  users unless you open it with an `unfolding` line (or mark it `abbrev`). This
  keeps checking fast and predictable.
- **`antt check` is the gate.** `antt check --no-cache FILE` elaborates and
  kernel-checks a file and everything it imports from source. A clean run says
  *N admitted, 0 rejected, 0 with holes* and exits 0.
- **`overflow-checks = true` is mandatory.** AnTT performs checked arithmetic
  while elaborating proofs. If the checker's own arithmetic wrapped, it could
  "prove" `⊥` (false). Building with overflow checks on is a **trust
  requirement**, not an optimization choice.

`rattle-ptx` is written directly in AnTT — no Rattle `.rt` code is needed for
the kernel model, because the target is assembly-level, and AnTT is expressive
enough to state the invariants.

---

## 4. Why upstream Rattle is x86-64 CPU-only

Rattle's verified backends target **x86-64 Linux executables**, and the formal
model of the machine lives in `x86-model/`: a detailed model of x86 processors
and Linux processes. That is a remarkable artifact, but it is fundamentally a
**CPU** story:

- The verified pipeline ends in x86 instructions running under Linux.
- A GPU is reached through a vendor driver: user code opens `/dev/nvidia*` and
  issues `ioctl` syscalls, which the CPU model does not model and which Rattle's
  verified backends do not emit.
- So, cleanly, **upstream Rattle has no path from a proof to a GPU kernel**.

Even setting verification aside, CPU-only execution hits a bandwidth wall.
A 28-core server sustains roughly **55–70 GB/s** of effective DDR bandwidth for a
streaming transform (our measured numbers: 69.75 GB/s at 16 GiB and 55.58 GB/s
at 128 GiB). High-throughput, data-parallel workloads — the kind GPUs exist for
— stall there.

## 5. How `rattle-ptx` bridges the gap

Instead of modelling a whole GPU and driver (an enormous surface), we verify the
**invariants that make the kernel safe and then trust a tiny, explicit seam**:

```
ptx-model/*.antt  ──antt check──▶  kernel.ptx  ──ptxas / driver JIT──▶  GPU
      (proved)                       (PTX 8.0)         (trusted TCB)
```

- **Proved here:** the PTX subset's state-space discipline, 64-bit index
  arithmetic and buffer bounds, SIMT warp/CTA coverage, barrier uniformity, and
  branch predication.
- **Trusted (TCB):** NVIDIA's `ptxas` assembler and the driver PTX JIT that turn
  `.ptx` into machine code, the thin `libcuda.so` launch shim, the AnTT kernel
  and native `nat` extension, and the hardware.

This is the standard verification bargain done honestly: shrink the trusted
base to something small and name it, rather than claim more than is checked.

---

## 6. The formal model, theorem family by theorem family

All files live in `ptx-model/`. Numbers below are the exact declaration counts
admitted by `antt check --no-cache` under `overflow-checks = on`
(**21 + 9 + 20 + 11 + 7 + 35 + 34 + 23 = 160 admitted, 0 rejected, 0 holes**).

### 6.1 `syntax.antt` — 21 declarations

**Target & address size (6).** PTX begins with directives that fix the machine.

```antt
pub data Target : Type 0 where sm_89 : Target
pub data AddressSize : Type 0 where size64 : AddressSize
unfoldable pub address-bits  : AddressSize → ℕ     -- size64 = 64
unfoldable pub address-bytes : AddressSize → ℕ     -- size64 = 8
pub record TargetSpec : Type 0 where
  target : Target
  address : AddressSize
pub spec : TargetSpec = record { target = sm_89; address = size64 }
```

*Why it matters:* the rest of the model is parameterized by "64-bit addresses on
`sm_89`". Making this explicit prevents silently reasoning about 32-bit pointers
or a different architecture.

**Words (2).**

```antt
abbrev pub U32 : ℕ → Type 0      -- U32 x = x < 2^32
abbrev pub U64 : ℕ → Type 0      -- U64 x = x < 2^64
```

*Why it matters:* `mad.wide.u32` multiplies two 32-bit values into a 64-bit
result; the word predicates let us say precisely which operands are 32-bit.

**State spaces & disjointness (5).**

```antt
pub data StateSpace : Type 0 where
  global : StateSpace
  shared : StateSpace
  reg : StateSpace
  local : StateSpace
  param : StateSpace

unfoldable pub space-tag : StateSpace → ℕ        -- global=0, shared=1, reg=2, …
pub global≠shared : global ≢ shared
pub global≠reg    : global ≢ reg
pub shared≠reg    : shared ≢ reg
```

*Why it matters:* PTX's `.global`, `.shared` and `.reg` spaces are **distinct**.
These are *proved* — from an injective numeric tag plus the fact that `0 ≠ 1`,
etc. — rather than assumed. That is what lets the memory model later conclude
that a global buffer and a shared buffer can never alias the same slot.

**`mad.wide.u32` & 64-bit thread indexing (4).**

```antt
unfoldable pub mad-wide-u32 : ℕ → ℕ → ℕ → ℕ      -- a*b + c
pub mad-wide-u32-eq : (a b c : ℕ) → mad-wide-u32 a b c ≡ a * b + c

unfoldable pub global-thread-index : ℕ → ℕ → ℕ → ℕ → ℕ
  -- gid_base + mad-wide-u32 blockIdx blockDim threadIdx
pub global-thread-index-suc : (gid_base blockIdx blockDim tid : ℕ) →
  global-thread-index gid_base blockIdx blockDim (suc tid)
    ≡ suc (global-thread-index gid_base blockIdx blockDim tid)
```

*Why it matters:* `blockIdx * blockDim` can exceed 32 bits even when each factor
fits. Widening the product into 64 bits (via `mad.wide.u32`) is exactly how the
kernel addresses buffers larger than 4 GiB — including the 128 GiB H200 buffer.
`global-thread-index-suc` says consecutive threads map to consecutive elements,
the basis for full coverage.

**Instruction & launch syntax (4).**

```antt
pub data Instr : Type 0 where
  mov  : ℕ → ℕ → Instr
  add  : ℕ → ℕ → ℕ → Instr
  mul  : ℕ → ℕ → ℕ → Instr
  madW : ℕ → ℕ → ℕ → ℕ → Instr
  ld   : StateSpace → ℕ → ℕ → Instr
  st   : StateSpace → ℕ → ℕ → Instr
abbrev pub RegFile : Type 0 = ℕ → ℕ
pub record Geometry : Type 0 where
  pub gridDim : ℕ
  pub blockDim : ℕ
abbrev pub InRange : Geometry → ℕ → ℕ → Type 0
  -- InRange g bid tid = (bid < g.gridDim) × (tid < g.blockDim)
```

*Why it matters:* this is the syntactic vocabulary the later proofs talk about —
loads/stores in a named space, a register file, and the launch geometry that
produces thread identifiers.

### 6.2 `memory.antt` — 9 declarations

**The buffer (1).**

```antt
pub record Buffer : Type 0 where
  space : StateSpace
  base : ℕ
  buf_bytes : ℕ
  len : ℕ
  region_fits : base + len * 4 ≤ buf_bytes
  addr_limit : buf_bytes < 2 ^ 64
```

*Why it matters:* `region_fits` is the *sizing invariant* — the `len` `f32`
elements starting at `base` fit inside `buf_bytes`. `addr_limit` keeps every byte
offset a genuine 64-bit quantity. Everything else is derived from these.

**Element geometry (1).**

```antt
unfoldable pub element-end : ℕ → ℕ → ℕ       -- base + idx*4 + 4
```

*Why it matters:* names the exclusive end of element `idx`'s 4-byte slot.

**Strict bounds safety (3).**

```antt
pub bounds-safe : (b : Buffer) (idx : ℕ) → idx < b.len →
  b.base + idx * 4 + 4 ≤ b.buf_bytes

pub bounds-safe-end : (b : Buffer) (idx : ℕ) (h : idx < b.len) →
  element-end b.base idx ≤ b.buf_bytes

pub element-end-u64 : (b : Buffer) (idx : ℕ) (h : idx < b.len) →
  b.base + idx * 4 + 4 < 2 ^ 64
```

*Why it matters:* this is the central safety obligation. If a thread's index is
in range, its 4-byte access ends **within** the allocation — no out-of-bounds
read or write, and the address still fits in 64 bits. Proved with the `omega`
linear-arithmetic tactic from `region_fits`.

**GPU-indexed safety (1).**

```antt
pub gid-bounds-safe : (b : Buffer) (gid_base bid bdim tid : ℕ) →
  global-thread-index gid_base bid bdim tid < b.len →
  b.base + global-thread-index gid_base bid bdim tid * 4 + 4 ≤ b.buf_bytes
```

*Why it matters:* it connects the *actual* GPU indexing expression
(`mad.wide.u32`-based) to the bounds theorem, so the guarantee is about the
address a real thread computes, not an abstract index.

**State-space aliasing (3).**

```antt
pub global-shared-apart : (bg bs : Buffer) →
  bg.space ≡ global → bs.space ≡ shared → bg.space ≢ bs.space
pub global-reg-apart : (bg br : Buffer) → bg.space ≡ global → br.space ≡ reg → …
pub shared-reg-apart : (bs br : Buffer) → bs.space ≡ shared → br.space ≡ reg → …
```

*Why it matters:* these lift the syntactic disjointness into the memory model:
a buffer in `.global` and one in `.shared` (or `.reg`) cannot be the same object,
so reasoning about one never silently changes the other.

### 6.3 `simt.antt` — 20 declarations

**Warp geometry (5).**

```antt
abbrev pub WarpSize : ℕ = 32
unfoldable pub warp-of : ℕ → ℕ            -- tid / WarpSize
unfoldable pub lane-of : ℕ → ℕ            -- tid % WarpSize
pub lane-bounded : (tid : ℕ) → lane-of tid < WarpSize
abbrev pub warps-per-block : ℕ → ℕ        -- blockDim / WarpSize
```

*Why it matters:* SIMT execution is fundamentally 32-wide. Proving every lane
index is `< 32` means no warp ever addresses a non-existent lane; warp/lane
decomposition is the vocabulary for reasoning about divergence and coverage.

**CTA grid bounds (3).**

```antt
abbrev pub cta-threads : Geometry → ℕ = g.gridDim * g.blockDim
abbrev pub Covers : (g : Geometry) (len : ℕ) → Type 0 = len ≤ cta-threads g
pub cta-covers-refl : (g : Geometry) → Covers g (cta-threads g)
```

*Why it matters:* `gridDim * blockDim` is how many threads a launch can address;
`Covers` is the predicate "this launch has enough threads for `len` elements",
and `cta-covers-refl` is the base case that a launch covers its own thread count.

**Uniform `bar.sync` (2).**

```antt
abbrev pub BarrierSafe : (blockDim reached : ℕ) → Type 0 = reached ≡ blockDim
pub barrier-safe-full : (blockDim : ℕ) → BarrierSafe blockDim blockDim
```

*Why it matters:* a `bar.sync` is safe only if all resident threads of the block
reach it. `BarrierSafe` says the number that arrive equals the block size;
`barrier-safe-full` proves the full-block case. A uniform guard preserves this,
which is why the kernel's guard is written to be uniform.

**Guarded execution vocabulary (4).**

```antt
pub data Effect : Type 0 where
  skip : Effect
  accessGlobal : Effect

unfoldable pub guard-effect : Bool → Effect   -- true ↦ accessGlobal, false ↦ skip
abbrev pub in-bounds : (gid len : ℕ) → Bool = ltb gid len
unfoldable pub run-thread : (gid len : ℕ) → Effect
  -- run-thread gid len = guard-effect (in-bounds gid len)
```

*Why it matters:* `Effect` is the model of the kernel body: either it skips, or
it performs the `.global` access. `run-thread` chooses based on `gid < len`,
exactly the `@%p1` predicate the assembled kernel evaluates.

**Guard facts (3).**

```antt
pub in-bounds-false : (gid len : ℕ) → len ≤ gid → in-bounds gid len ≡ false
pub in-bounds-true  : (gid len : ℕ) → gid < len → in-bounds gid len ≡ true
unfoldable pub touches-global : Effect → Bool   -- skip ↦ false, accessGlobal ↦ true
```

*Why it matters:* converts the *arithmetic* facts `gid ≥ len` / `gid < len` into
the *Boolean* predicate the branch uses, and records whether an effect touches
`.global`.

**The safety theorems (3).**

```antt
pub out-of-range-skips : (gid len : ℕ) → len ≤ gid → run-thread gid len ≡ skip

pub out-of-range-no-global :
  (gid len : ℕ) → len ≤ gid → touches-global (run-thread gid len) ≡ false

pub in-range-accesses : (gid len : ℕ) → gid < len → run-thread gid len ≡ accessGlobal
```

*Why it matters:* these are the headline results. A thread with `gid ≥ len`
takes `@%p1 bra DONE`, which is modeled as `skip`; and `skip` provably performs
**no `.global` access** (`touches-global ≡ false`). In-range threads do perform
the access, which then obeys the buffer-bounds theorem from `memory.antt`.

Together: every launched thread is type-correct and memory-safe — it either does
a provably in-bounds access or provably does nothing.

---


### 6.4 `reduce.antt` — 11 declarations

A 256-thread CTA reduces a 16 GiB `f32` array through a 1,024-byte `.shared`
scratchpad with a stride-halving tree and a uniform `bar.sync` at each level.

```antt
abbrev pub SharedLen  : ℕ = 256
abbrev pub SharedBytes: ℕ = 1024

pub shared-start-safe  : (i : ℕ) → i < SharedLen → i*4 < SharedBytes
pub shared-bounds-safe : (i : ℕ) → i < SharedLen → i*4 + 4 ≤ SharedBytes
pub shared-access-safe : (base i : ℕ) → i < SharedLen →
  base + i*4 + 4 ≤ base + SharedBytes
pub reduce-barrier-safe : BarrierSafe 256 256          -- via barrier-safe-full
pub reduce-global-safe  : (b : Buffer) (idx : ℕ) → idx < b.len →
  b.base + idx*4 + 4 ≤ b.buf_bytes
pub reduce-strided-safe : (b : Buffer) (gid stride k : ℕ) →
  gid + k*stride < b.len → … ≤ b.buf_bytes
unfoldable pub tree-width : ℕ → ℕ                       -- 256, 128, …, 1
pub tree-width-8 : tree-width 8 ≡ 1                     -- 8 barriers
pub tree-index-safe : (i : ℕ) → i < SharedLen → i*4 + 4 ≤ SharedBytes
```

*Why it matters:* every shared read/write stays in `[0, 1024)` bytes, every
barrier is uniform across all 256 threads (no divergence deadlock), and every
global read is in bounds. `tree-width 8 ≡ 1` checks the schedule terminates.

### 6.5 `gemm.antt` — 7 declarations

A 16×16 tiled `f32` GEMM stages A and B tiles in `.shared`, with two uniform
`bar.sync` barriers per K-tile iteration.

```antt
abbrev pub TileDim : ℕ = 16
pub tile-elems : TileDim * TileDim ≡ 256
pub tile-index-bounded : (ty tx : ℕ) → ty < TileDim → tx < TileDim →
  ty*TileDim + tx < 256
pub gemm-shared-bounds : (i : ℕ) → i < 256 → i*4 + 4 ≤ 1024
pub gemm-global-safe : (b : Buffer) (idx : ℕ) → idx < b.len → … ≤ b.buf_bytes
pub gemm-load-barrier-safe    : BarrierSafe 256 256
pub gemm-compute-barrier-safe : BarrierSafe 256 256
```

*Why it matters:* `ty*16 + tx < 256` proves every tile coordinate lands in the
tile, and the two per-K-tile barriers are uniform. Together with the global
bounds lemma, the tiled GEMM is memory-safe.

### 6.6 `compiler.antt` — 35 declarations

A typed kernel IR (`KExpr`/`KStmt`/`KernelIR`) and a total lowering
`compile-ir : KernelIR → List PtxInstr`, with a safety-refinement theorem.

```antt
pub data PtxInstr where
  pLoadGlobal  : (b : Buffer) (idx : ℕ) (h : idx < b.len) (dst : ℕ) → PtxInstr
  pStoreGlobal : (b : Buffer) (idx : ℕ) (h : idx < b.len) (src : ℕ) → PtxInstr
  pLoadShared  : (idx : ℕ) (h : idx < SharedLen) (dst : ℕ) → PtxInstr
  … pFma pAdd pMul pGuardBegin pGuardEnd (pBar : BarrierSafe 256 256)

pub data KExpr where
  kLoadGlobal : (b : Buffer) (idx : ℕ) (h : idx < b.len) → KExpr
  kLoadShared : (idx : ℕ) (h : idx < SharedLen) → KExpr
  kFma kAdd kMul : KExpr → KExpr → KExpr      -- + kInt kVar

pub data KStmt where
  kStoreGlobal : (b : Buffer) (idx : ℕ) (h : idx < b.len) (e : KExpr) → KStmt
  kStoreShared : (idx : ℕ) (h : idx < SharedLen) (e : KExpr) → KStmt
  kGuardGid    : (gid len : ℕ) (s : KStmt) → KStmt
  kBarSync     : (h : BarrierSafe 256 256) → KStmt
  kSeq         : KStmt → KStmt → KStmt

unfoldable pub compile-ir : KernelIR → List PtxInstr
pub compile-preserves-safety : (ir : KernelIR) → WellTypedIR ir →
  AllInstrsSafe (compile-ir ir)
pub compile-safe : (ir : KernelIR) → AllInstrsSafe (compile-ir ir)
```

The IR is *intrinsically typed*: global/shared accesses carry their bounds proof
and barriers carry their `BarrierSafe` certificate, so an out-of-bounds or
divergent kernel cannot be constructed. `compile-ir` propagates those
certificates into `PtxInstr`, and `AllInstrsSafe` checks the emitted list. The
proof is a structural induction (`append-safe`, `compile-expr-safe`,
`compile-stmt-safe`). The Rust `ptx-emitter` crate mirrors the same function to
emit PTX text; its fidelity to `compile-ir` is trusted (validated by `ptxas` and
execution), while the IR→instruction safety itself is proved here.

The module also contains the executable IR (`KernelIR` with parameter and
register bindings), `compile-ir`, `MemState`, `eval-ir` and
**`compile-simulates-ir`** (10 of the 26 declarations). The simulation theorem
runs the compiled FMA list under `semantics.step-instr` and shows its final
global memory equals `eval-ir`.

### 6.7 Negative tests — the model rejects real GPU bugs

Four modules under `ptx-model/negative/` are *intentionally* unsafe and must
fail `antt check --no-cache`:

| Module | Bug | Refusal |
|---|---|---|
| `neg_oob_off_by_one` | `idx ≤ len` instead of `idx < len` | `TacticRefused` (omega cannot prove the OOB access) |
| `neg_state_space_mixup` | `.shared` proof passed where `.global` is required | `TypeMismatch` |
| `neg_divergent_barrier` | `bar.sync` under `lane-of gid < 16`, claiming 256 arrivals | `TypeMismatch` |
| `neg_overflow_offset` | 32-bit `idx*4` without `mad.wide.u32` on >4 GiB | `TacticRefused` |

`./scripts/test_negative.sh` runs all four and asserts a non-zero exit for each:
**5/5 correctly rejected**.

### 6.8 `semantics.antt` — 34 declarations

An executable small-step machine over the restricted PTX subset:

```antt
pub record ThreadState where
  params r64 f32 : … ; pred : ℕ → Bool ; gmem smem : ℕ → ℕ
  pc alloc salloc : ℕ ; fma : ℕ → ℕ → ℕ → ℕ ; gwritten : List ℕ ; halted : Bool

unfoldable pub step-instr : PtxInstr → ThreadState → Option ThreadState
-- ld.param, mov, mad.wide.u32, setp.ge, @p bra, shl.b64, add.u64,
-- ld.global, fma.rn, st.global, ret

pub step-preserves-bounds : (i : PtxInstr) (s : ThreadState) →
  Wf s → step-safe s i → WfOpt (step-instr i s)
```

`Wf s` is `AllBelow s.alloc s.gwritten`: every global store recorded so far lies
below the allocation. `step-preserves-bounds` shows one step cannot break it
(a `stGlobal` adds its address only with the `step-safe` witness `addr < alloc`).

### 6.9 `cta_reduce.antt` — 23 declarations

A 256-thread CTA over `Shared = (i : ℕ) → i < 256 → ℕ`: `bar-sync` (lockstep
barrier), `reduce-step` (the tree step), `barrier-id`, `stride-index-in-range`,
`race-free` (a write at `i < stride` is strictly below a read at `j+stride`),
`reduce-step-correct`, and `halve`/`halve-progress` (the stride strictly
decreases).

**M3 additions.** `semantics.antt` also carries a `(StateSpace, addr, width)`
read/write trace, finite-width (wrapping) 32/64-bit arithmetic,
`run-fuel`/`run-preserves-safety`, and `compiler.antt` proves
`compile-terminates-cleanly` and `end-to-end-refinement` (termination at `ret`,
`Wf`, and `final-gmem ≡ eval-ir`). The golden file
`ptx-model/golden/fma.ir.ptx` is the AnTT-evaluated `compile-ir`, checked
instruction-by-instruction against the emitter.

**M3.2 PC-driven execution.** `run-fuel` fetches `prog[s.pc]`, halts on `halted`/PC-off-end, and `braIf` redirects the PC; `ldGlobalPred`/`ldSharedPred` skip the lookup and trace when predicated off; `full-kernel-safe`/`full-kernel-refinement` cover out-of-range and in-range threads over the guarded branch sequence; the golden includes `braIf` and the checker compares the full list to it. `cta_reduce.antt` is an abstract lockstep schedule model.

**M3.1 hardening.** `setp.ge` precedes `ld.global`, so out-of-range threads
record `reads ≡ []` and `writes ≡ []`; `run-fuel` halts at `ret` (`halt-stops`);
`full-kernel-refinement`/`full-kernel-safe` prove in/out-of-range over the authoritative `compile-ir`;
`CtaState` carries per-thread locals, shared memory and barrier arrivals;
the checker strictly parses every instruction (incl. `@p bra`/labels/directives);
`fma.rn.f32` IEEE-754 rounding is in the TCB.

## 7. What the numbers mean: latency vs. throughput

The benchmark separates two very different scales:

- **Throughput** (bandwidth, big buffers): on H200 the verified `fma` sustains
  **2,736.69 GB/s** vs **56.01 GB/s** on 28 cores — **47.60×**.
- **More kernels** (L4, 16 GiB / 4096²): shared-tree reduce reads at
  **260.40 GB/s** (3.54×) and the tiled GEMM reaches **1,445.36 GFLOPS**
  (8.97×).
- **On H200** (128 GiB / 4096²): fma **2,736.69 GB/s** (48.86×), reduce
  **4,714.34 GB/s** read (45.58×), GEMM **8,013.64 GFLOPS** (40.26×).
- **Versus native CUDA C++ / cuBLAS**: fma and reduce are at parity
  (0.99–1.01×); the simple 16×16 tiled GEMM is 6.37–10.82× slower than cuBLAS
  SGEMM.
- **Latency** (dispatch): a single kernel launch costs only **~3.4–4.5 µs** of
  host overhead (warm, 4 KiB). A 128 GiB job at **100 ms** is thousands of
  dispatch-latencies of real work.

`max_abs_err = 0` on every run: the GPU and CPU compute bit-identical results on
the benchmark data, so the speedup is not bought with numerical drift.

---

## 8. Check it yourself

On a machine with AnTT built (`~/rattle/antt/target/release/antt`) and the repo
synced to a GPU host:

```sh
antt check --no-cache ptx-model/syntax.antt     # 21 admitted, 0 rejected, 0 holes
antt check --no-cache ptx-model/memory.antt     #  9 admitted, 0 rejected, 0 holes
antt check --no-cache ptx-model/simt.antt       # 20 admitted, 0 rejected, 0 holes
antt check --no-cache ptx-model/reduce.antt     # 11 admitted, 0 rejected, 0 holes
antt check --no-cache ptx-model/gemm.antt       #  7 admitted, 0 rejected, 0 holes
antt check --no-cache ptx-model/compiler.antt   # 35 admitted, 0 rejected, 0 holes
antt check --no-cache ptx-model/semantics.antt  # 34 admitted, 0 rejected, 0 holes
antt check --no-cache ptx-model/cta_reduce.antt # 23 admitted, 0 rejected, 0 holes
```

The correspondence checker and full reproducibility bundle:
`./scripts/check_correspondence.sh` and `./scripts/reproduce_paper.sh`
(writes `results/l4_summary.json` / `results/h200_summary.json`).

The negative suite is run via the remote wrapper:
`./scripts/remote_run.sh './scripts/test_negative.sh'`.

`--no-cache` is important for a public verdict: it re-elaborates and re-checks
from source instead of trusting a previous run's cache. A clean run's exit code
is 0. See the repository `README.md` for the multi-architecture `ptxas` check
and the 16 GiB / 128 GiB benchmark commands.

---

## 9. Trusted computing base (TCB), precisely

| Trusted | Why |
|---|---|
| AnTT **kernel** + correctness of the elaborator/serializer | checks the proof terms |
| AnTT **native `nat` extension** | computes natural-number arithmetic in `omega` etc. |
| Rust toolchain building AnTT | builds the checker |
| **`ptxas`** | encodes `.ptx` into machine code for `sm_89/90/120` |
| **Driver PTX JIT** | compiles the committed PTX for the actual device |
| **`ptx-emitter`** | trusted Rust mirror of `compile-ir` (validated by strict golden correspondence + `ptxas`) |
| **IEEE-754 `fma.rn.f32` rounding** | hardware rounding, modelled abstractly by `fma` |
| **`libcuda.so` shim** (`cuda-runtime`) | performs the actual launch and copies |
| **Hardware** | executes what it is given |

Not in the TCB: the 160 modeled declarations and their proofs (those are the
thing being checked). Also *not* claimed: that the Rust/FFI runtime code is
proved, or that the concrete `.ptx` is derived from the model by a verified
compiler — that refinement is established by specification plus
multi-architecture assembly validation and empirical verification.

Rattle and AnTT are research previews and are **not security audited**. This
repository is suitable for research and benchmarking, not for deploying or
verifying untrusted code.

---

## 10. Mini-glossary

- **PTX** — NVIDIA's parallel thread execution virtual assembly; the driver JITs
  it to real machine code.
- **`sm_89` / `sm_90` / `sm_120`** — NVIDIA virtual architecture names: Ada (L4),
  Hopper (H200), Blackwell.
- **CTA / block / grid** — a grid launches many blocks; each block has a number
  of threads (`blockDim`); `gridDim × blockDim` threads total.
- **Warp** — 32 threads that execute together.
- **`gid`** — global thread index: `blockIdx * blockDim + threadIdx`, widened to
  64 bits with `mad.wide.u32`.
- **`.global` / `.shared` / `.reg`** — disjoint memory/state spaces in PTX.
- **TCB** — trusted computing base: everything not formally verified that the
  overall claim depends on.
