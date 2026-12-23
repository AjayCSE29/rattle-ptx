# rattle-ptx — Agent Rules

Formal PTX 8.0 model (AnTT), a CUDA driver-API runtime, and a GPU-vs-CPU memory
bandwidth benchmark. Source lives on the laptop; everything heavy runs on the
remote NVIDIA GPUs (L4 for checks, H200 for the 128 GiB run).

## Split architecture (MANDATORY)

- **All source, specs and scripts live here** in `/rattle-ptx` on the local
  laptop (no GPU). Keep the tree lean: no build artifacts or large data.
- **Never** run `cargo build`, `antt`, `ptxas`, or allocate multi-GB buffers on
  the laptop. Never write `*.cubin`, `*.bin`, `target/` or large data here.
- **All** builds, AnTT proof/type checks, `ptxas` validation and benchmarks run
  on the remote VMs inside `~/rattle-ptx-work/`, populated by `rsync`.

## Remote execution

Hosts come from a local `.env` (copy `.env.example`) or the environment; both
wrappers source `.env` when present:

```sh
cp .env.example .env          # then edit L4_HOST / H200_HOST
./scripts/remote_run.sh '<command>'        # L4: checks, ptxas, builds
./scripts/run_h200.sh                      # H200: 128 GiB bench (default)
./scripts/check_targets.sh                 # ptxas sm_89 / sm_90 / sm_120
```

- `remote_run.sh` rsyncs the tree (`--exclude '.git' 'target' '*.cubin' '*.bin'`)
  to `L4_HOST` and runs `<command>` in `~/rattle-ptx-work/` with
  `~/.cargo/bin` and `/usr/local/cuda/bin` on `PATH`.
- `run_h200.sh` mirrors it for `H200_HOST` and defaults to
  `cargo run --release -- 128`; it bootstraps Rust on a fresh H200 if needed.
- Both use `ssh -o StrictHostKeyChecking=accept-new`.
- AnTT lives at `~/rattle/antt/target/release/antt` on the L4
  (`~/rattle` = clone of `https://github.com/anthropics/rattle`).

## AnTT requirement

AnTT performs checked arithmetic while elaborating proofs, so **crates must be
built with overflow checks enabled**:

```toml
[profile.release]
overflow-checks = true
```

or export `RUSTFLAGS="-C overflow-checks=on"`. Never rely on release-mode
wrapping arithmetic for anything the checker evaluates.

## Validation commands

All run on the L4 VM via `./scripts/remote_run.sh` unless noted.

```sh
# AnTT: elaborate + type-check every model module from source (0 rejected)
for f in syntax memory simt reduce gemm compiler semantics; do
  ~/rattle/antt/target/release/antt check --no-cache ptx-model/$f.antt
done
./scripts/remote_run.sh './scripts/test_negative.sh'   # 4/4 unsafe modules rejected

# PTX assembler validation for every target of interest
./scripts/check_targets.sh   # ptxas --gpu-name sm_89 | sm_90 | sm_120

# GPU-vs-CPU benchmark (fma default; also --kernel reduce|gemm)
cargo run --release -- 16                        # fma, 16 GiB
cargo run --release -- 16 --kernel reduce        # shared-tree reduce
cargo run --release -- --kernel gemm --n 4096     # tiled GEMM
H200_HOST=user@host ./scripts/run_h200.sh         # H200, 128 GiB fma
```

The benchmark allocates `GiB * 2^28` `f32` (16 GiB = `4_294_967_296`,
128 GiB = `34_359_738_368`) in RAM at runtime — no data files are written. It
prints time, effective bandwidth, GPU speedup, `max_abs_err`, and the warm
single-kernel dispatch overhead (4 KiB, 1,000 iterations, microseconds).
