# Mojit: a Python JIT that generates specialised Mojo kernels

Status: draft v2, for review. The original spec is kept in `mojit-v1.md`.

## What changed from v1

- **The proof of concept now ends on stencils and layouts, not on 1D elementwise.**
  Elementwise fusion is still built first because it proves the pipeline, but on its
  own it competes with NumExpr and Numba and shows nothing new.
- **Success is measured against hand-written Mojo.** The target is the
  `chunk-stenciler-mojo` kernels, not just eager NumPy.
- **Layout belongs to the array, not to the call.** Measured relayout costs 2–3× the
  kernel itself (see §2), so converting layout on every call would wipe out any gain.
- **Stencil kernels are specialised on shape by default.** Elementwise kernels still are
  not.
- **float32 and float64 are both supported from the start.**
- **Opt-in multithreading** (`parallel=True`).
- **Every Mojit function is valid NumPy.** The undecorated function is the test oracle.
- **The IR follows ArrIR's semantic rules,** so an ArrIR adapter can come later without
  redesign.
- **The interop mechanism is decided by a smoke test,** not assumed.

## 1. Vision

Mojit is a restricted Python numerical JIT with Mojo as the code-generation backend. It
keeps **what** is computed (the logical expression) separate from **how** it runs (the
physical schedule): dtype, SIMD width, threading, traversal order, tiling, memory layout
and chunk size. The same logical function can be compiled under different schedules,
and the schedules can be benchmarked against each other or autotuned.

It is not a general Python-to-Mojo transpiler. It parses a small, documented subset of
Python, lowers it to a small expression IR, and instantiates Mojo kernel templates. Mojo
handles instruction selection, register allocation and native compilation.

The research question: **can kernels generated from a Python schedule match hand-written
Mojo on layout-sensitive workloads, and can Mojit search the schedule space faster than
a person can?**

## 2. Motivating evidence

From `~/chunk-stenciler-mojo/results/scaling.csv`: 4×4×4 block mean, float32, cube of
edge n, best of repeated runs in µs, osx-arm64, single thread.

| n | strided SIMD | chunked C=4 | C=8 | C=16 | C=32 | C=64 | C=128 | relayout C=4 |
|---|---|---|---|---|---|---|---|---|
| 256 | 1038 | 1013 | 1025 | 1095 | **3004** | 1678 | 1492 | 2619 |
| 512 | 14384 | **11909** | – | – | – | – | – | 31851 |

What this tells Mojit:

1. **Layout pays off only at larger sizes.** At n=512, chunked storage beats strided
   (about 17% on best time). At n≤256 the two are about the same.
2. **Relayout is expensive:** 2.6× the kernel at n=256 and 2.7× at n=512. A layout is
   only worth it if the array stays in that layout across many calls.
3. **Performance is not monotone in chunk size.** C=32 is about 3× slower than C=4 at
   n=256, and no simple model predicts that. This is the case for autotuning.
4. **The hand-written kernels take shape as compile-time parameters**
   (`StridedArray[Z, Y, X]`, `ChunkedArray[Z, Y, X, C]`). Generated kernels should do
   the same.

These are one machine's numbers and medians are noisier than best times. Phase 2 re-runs
them through Mojit before drawing conclusions.

## 3. PoC scope: three phases

| Phase | Deliverable | Done when |
|---|---|---|
| 0 | Interop smoke test | A hand-written Mojo kernel reads and writes a NumPy buffer from Python with no copy. Per-call overhead and cold compile time are measured. |
| 1 | Fused elementwise | `@mojit.jit` compiles 1D float32 and float64 elementwise expressions into one SIMD loop, optionally parallel. The full test suite passes. |
| 2 | Stencils and layouts | A decorated 3D block mean and a slice stencil compile to shape-specialised kernels under `strided` and `chunked(C)` layouts. The generated kernel's median is within 10% of the hand-written `arrays.mojo` kernel for the same configuration. |
| 3 (stretch) | Autotuning | `autotune=` searches C (and unroll) for a kernel and shape. It picks a configuration within 10% of the best found by exhaustive search, and caches the choice. |

Stop after phase 2 if phase 3 does not fit. Do not start GPU, reductions beyond block
mean, broadcasting or general dtype promotion.

## 4. User-facing API

### Phase 1

```python
import numpy as np
import mojit

@mojit.jit
def transform(x, y):
    a = x * 2.0
    b = y * 3.0
    return a + b

x = np.arange(1_000_003, dtype=np.float64)
y = np.ones_like(x)
result = transform(x, y)        # cold: generate, compile, import, run
result = transform(x, y)        # warm: cached kernel

fast = mojit.jit(parallel=True)(transform.py_func)
transform.py_func(x, y)         # the undecorated function, used as the test oracle
transform.inspect_source((x, y))  # generated Mojo source for this signature
```

### Phase 2

```python
@mojit.jit
def block_mean(x):
    Z, Y, X = x.shape
    return x.reshape(Z // 4, 4, Y // 4, 4, X // 4, 4).mean(axis=(1, 3, 5))

@mojit.jit
def smooth_z(x):
    return (x[:-2, 1:-1, 1:-1] + x[1:-1, 1:-1, 1:-1] + x[2:, 1:-1, 1:-1]) / 3.0

a = np.random.default_rng(0).random((256, 256, 256), dtype=np.float32)

block_mean(a)                                 # strided layout, NumPy in, NumPy out

c = mojit.array(a, layout=mojit.Chunked(16))  # one explicit, timed relayout
block_mean(c)                                 # chunked kernel; result is a NumPy array
c.to_numpy()                                  # explicit conversion back
```

Both functions are valid NumPy, so `block_mean.py_func(a)` gives the reference result.

The schedule can also be given on the decorator, which is how phase 3 works:

```python
@mojit.jit(parallel=True, autotune={"C": [4, 8, 16, 32, 64, 128], "unroll": [1, 2, 4]})
def block_mean(x): ...
```

## 5. Architecture

```mermaid
flowchart TD
    A[Decorated Python function] --> B[AST]
    B --> C[Validate and lower to logical IR]
    C --> D[Simplify and fuse]
    E[Runtime descriptors: dtype, shape, layout] --> F[Schedule: SIMD, threads, layout, C, unroll]
    D --> F
    F --> G[Instantiate Mojo template]
    G --> H[Compile and load native module]
    H --> I[Memory and disk cache]
    I --> J[Execute over borrowed buffers]
```

Modules, each with a narrow job:

```text
pyproject.toml / pixi.toml
README.md
src/mojit/
  __init__.py      public API: jit, array, Chunked, Strided
  decorator.py     dispatch, signature binding, cache lookup
  frontend.py      AST validation and lowering
  ir.py            frozen dataclass IR nodes and canonical printing/hashing
  schedule.py      physical parameters and their validation
  codegen.py       template instantiation, hygienic identifiers
  compiler.py      build, load, disk cache, diagnostics
  runtime.py       argument validation, buffer handoff, mojit.array
  templates/
    elementwise.mojo.tmpl
    block_reduce.mojo.tmpl
    stencil.mojo.tmpl
tests/
  test_frontend.py  test_ir.py  test_codegen.py  test_jit_elementwise.py
  test_jit_stencil.py  test_layout.py
benchmarks/
  elementwise.py  block_mean.py  (compares against ../chunk-stenciler-mojo)
smoke/
  interop.mojo  interop.py
examples/
  basic.py  stencil.py
```

## 6. Phase 0: interop smoke test

Toolchain: Mojo 1.2.0 (`2016d0cd`), currently installed in `~/chunk-stenciler-mojo/.pixi`.
Create a separate pixi environment for Mojit with the same channels (`conda-forge`,
`https://conda.modular.com/max`) and pin the Mojo version.

Try both candidate mechanisms and record which works and what it costs:

| | (a) Python extension module | (b) Shared library with C ABI |
|---|---|---|
| Build | `mojo.importer` / `PythonModuleBuilder`, import the `.mojo` file | `mojo build` to a shared library, exporting C-ABI functions |
| Call | Python → `PythonObject` arguments | `ctypes` with pointer and length arguments |
| Buffer | `from_numpy_array`, if it exists in 1.2, or the address as an int | `arr.ctypes.data` → `UnsafePointer` |
| Questions | Does module registration work in 1.2? Per-call overhead? | Does 1.2 support `@export` / shared-library output on osx-arm64? |

Measure and record:

- Cold compile time for a trivial kernel and for a 3D stencil kernel.
- Per-call overhead on a zero-length array.
- That no copy happens: the kernel writes into a NumPy-allocated output, and Python
  sees the writes.
- The SIMD width Mojo reports for float32 and float64 on this machine.

Pick the mechanism with lower per-call overhead that works reliably, and write the
reasoning in the README. Whichever wins, Python allocates every buffer and keeps the
references alive for the whole call. Mojo only borrows.

Check every Mojo API against the installed version's docs and the `mojo-syntax` /
`mojo-python-interop` skills. All Mojo below is illustrative.

## 7. Phase 1: fused elementwise contract

- Functions are defined in source files, take positional array arguments, and contain
  only simple local assignments and one `return`.
- Inputs are 1D, equal-length, C-contiguous, aligned, native-endian NumPy arrays. All
  inputs share one dtype: float32 or float64. Mixed dtypes are an error, not a
  promotion.
- Operations: `+ - *`, unary minus, and finite int or float literals, which are cast to
  the array dtype. Division is allowed too, since it is needed for the stencil. No
  broadcasting except scalar literals. No calls, globals, closures, loops or side
  effects.
- **One fused loop** with SIMD loads and stores, and no full-size temporaries.
  Subexpressions are emitted once in SSA order, not duplicated by recursion.
- **Tail handled correctly** at every length, including 0. Nothing reads or writes past
  the end of an array.
- `parallel=True` splits the range into chunks and runs them with Mojo's
  `parallelize`. Chunks are at least a minimum size, so small arrays stay on one
  thread. Benchmarks always label the thread count.
- Cache key: canonical IR hash, dtype, rank, layout, schedule, template version, Mojo
  version and target. **Not length.**
- Lists are not accepted. Callers convert them with `np.asarray` themselves. Mojit
  never casts or copies silently.

## 8. Phase 2: stencils and layouts contract

### Supported syntax (beyond phase 1)

- Unpacking shape, `Z, Y, X = x.shape`, binding names usable only in reshape arguments.
- **Block reduce:** exactly
  `x.reshape(Z // B, B, Y // B, B, X // B, B).mean(axis=(1, 3, 5))`, where `B` is an int
  literal and the axes are exactly `(1, 3, 5)`. Each of Z, Y and X must be divisible by
  B, checked at call time with a clear error. Anything else is rejected.
- **Slice stencils:** basic slices `x[a:b, c:d, e:f]` on 3D inputs, where every bound is
  an int literal, negative literal or omitted, and the step is 1. Every slice in an
  expression must produce the same output shape. Mojit checks this at call time and
  rejects mismatches. Slices combine with phase 1 arithmetic.

### Execution

- Rank 3 only. float32 and float64.
- **Shapes are compile-time parameters** for these kernels, so the cache key includes
  the full shape. Each new shape recompiles, and the cold compile is reported. A later
  option may allow dynamic shapes for comparison.
- **Layouts:**
  - `Strided`: an ordinary C-contiguous NumPy array.
  - `Chunked(C)`: a `mojit.array` that owns a contiguous native buffer of C³ chunks in
    chunk-major order. This is exactly `ChunkedArray[Z, Y, X, C]` in
    `chunk-stenciler-mojo/arrays.mojo`. Each of Z, Y and X must be divisible by C. Edge
    padding is out of scope.
- `mojit.array(ndarray, layout=...)` does the relayout once, explicitly. It returns a
  handle that records the logical shape, dtype and layout, and keeps the source of truth
  for its buffer. Relayout has its own benchmark row and is never inside a kernel
  timing.
- Outputs are always strided NumPy arrays allocated by Python.
- Templates take shape, dtype, layout, C, SIMD width and unroll as compile-time
  parameters. The generator fills in the expression body and the access functions.
  Port the `fold4` deinterleave trick and the chunk-addressing logic from `arrays.mojo`
  rather than rediscovering them.

### Success criterion

For n ∈ {128, 256, 512}, compare `block_mean` across three configurations: strided,
`Chunked(4)` and `Chunked(16)`. The generated kernel's median, warm and single-threaded,
must be within 10% of the matching hand-written kernel in `chunk-stenciler-mojo`, run
on the same machine in the same session. If it is not, report the gap and the cause (for
example, from comparing the assembly) rather than tuning until it passes.

## 9. Phase 3 (stretch): autotuning

- Candidates are the Cartesian product of the `autotune` dict, bounded by
  `max_candidates`, with a compile-time budget.
- Each candidate is compiled, checked against `py_func` on a small input, then timed on
  the real shape with repeated runs. Ranking uses the median.
- The winner is cached on disk, keyed on kernel hash, shape, dtype and machine
  fingerprint (CPU brand, core count, Mojo version).
- Report the whole sweep, not just the winner. The C=32 anomaly in §2 should show up
  again or be explained.
- Kernels below a size threshold are not tuned.

## 10. Frontend

- Use `inspect.getsource`, `textwrap.dedent` and `ast.parse`. Source that can't be found
  (REPL, `exec`, lambdas) gives an error that says so.
- Validate the **whole** function before generating anything. Reject the following, each
  with a message that points at the source line:
  - unknown names, globals, calls (other than the whitelisted `reshape`/`mean` form),
    attribute access other than `.shape`, `.reshape` and `.mean`, augmented assignment,
    reassigning an argument, keyword, default, `*args` or `**kwargs` parameters,
    annotations, zero-argument functions, and decorators other than `mojit.jit`
  - statements after `return`, and a function with no `return`
- Never evaluate user AST. Never put a user string into generated source. Only
  validated IR nodes are rendered, and identifiers are generated (`v0`, `v1`, ...).

## 11. Logical IR

Frozen dataclasses: `Input(i)`, `Const(value)`, `Unary(op, x)`, `Binary(op, x, y)`,
`Slice(input, offsets, extents)`, `BlockMean(input, B)`. The IR is a DAG with shared
subexpressions deduplicated by structural hashing. Its canonical text form is what gets
hashed.

Semantic rules, taken from ArrIR, so a future ArrIR → Mojit adapter is a mechanical
lowering:

- **Meaning is explicit:** every node carries its dtype. Literals are cast to the array
  dtype at lowering time, and the IR records it.
- **No silent approximation:** if a construct can't be compiled exactly under the
  documented semantics, it is rejected. There is never a fallback to NumPy.
- **No reassociation.** Evaluation order follows Python's left-to-right order.
  `block_mean` sums in a fixed documented order (the same order as `arrays.mojo`) and
  multiplies by `1/B³`. Its tolerance against NumPy's `mean` is documented, since NumPy
  uses pairwise summation.
- **FMA contraction policy:** off by default, so results match eager NumPy bit for bit
  on elementwise kernels. `contract=True` allows FMA, and the tests use a tolerance for
  it. Verify how to control contraction in Mojo 1.2. If it can't be disabled, document
  that and switch the elementwise tests to ULP tolerances.

## 12. Compilation and caching

1. The key is a SHA-256 over the canonical IR, dtypes, shape (stencil kernels only),
   layout, schedule, template version, codegen version, Mojo version, target and the
   chosen interop mechanism.
2. Source goes to `~/.cache/mojit/<key>/kernel.mojo`, or `$MOJIT_CACHE_DIR`. Module
   names come from the key, so they never collide.
3. Build with the mechanism chosen in phase 0. On failure, raise
   `MojitCompileError` with the compiler's stderr and the path to the kept source.
4. **Cache on disk from the start.** Cold compiles take seconds, so recompiling every
   session would make phase 2 and 3 benchmarks painful.
5. Keep a memory cache of loaded callables, and take a per-key lock around compilation.
6. If the toolchain is missing, raise `MojitToolchainError` with install instructions.

This is runtime compilation of source code, not a low-latency machine-code JIT. The
README must say so and give cold compile times.

## 13. Benchmarking

- **Elementwise:** sizes 10³, 10⁵, 10⁶, 10⁷. Compare eager NumPy, Mojit warm (1 thread),
  Mojit warm (N threads, labelled), Mojit cold, and NumExpr and Numba if installed.
- **Block mean:** n ∈ {64, 128, 256, 512}. Compare NumPy `reshape().mean()`, hand-written
  Mojo, and Mojit for each layout and C. Relayout gets its own row.
- Check correctness before timing. Report the median and best of repeated runs, plus
  the environment: CPU, OS, Mojo version, NumPy version, thread count, dtype, and
  whether allocation is included. Write the results as CSV in `results/`, with the same
  columns as `chunk-stenciler-mojo/results/scaling.csv`.
- Claim no speedup until it has been measured.

## 14. Tests and acceptance

- **Frontend:** accepts every example in §4. Rejects each construct listed in §10 with
  an error naming the line.
- **IR:** structural hashing deduplicates shared subexpressions. The canonical form is
  stable across runs.
- **Codegen:** output is deterministic. Distinct IR, schedule or dtype gives a distinct
  module name. A golden test checks that the generated elementwise source has exactly
  one loop and SIMD loads and stores.
- **Correctness against `py_func`:**
  - Elementwise: random, negative, zero, ±inf and NaN inputs, at lengths 0, 1, 3, 7,
    16, 17, 1025 and 1_000_003, for float32 and float64.
  - Block mean and stencils: several shapes, each layout, and C ∈ {4, 8, 16}.
- **Rejection:** unequal shapes, wrong rank, mixed or unsupported dtype, non-contiguous,
  byte-swapped, misaligned (if alignment is required), shape not divisible by B or C,
  and slice shape mismatch.
- **Safety:** inputs are unchanged, and the output has its own storage.
- **Caching:** the same elementwise signature at different lengths compiles once. A
  stencil at a new shape compiles again. A second Python process gets a disk cache hit.
- **Integration tests** are marked `@pytest.mark.mojo`. They are skipped with an
  explicit "Mojo toolchain not found" reason, never passed silently.

## 15. Relationship to ArrIR

They stay independent for now: no shared code and no dependency. The shared parts are
semantic: explicit dtypes, refuse rather than approximate, and deterministic plans.
Later, Mojit could become an ArrIR adapter for fast local CPU execution, mapping ArrIR
elementwise and select plans onto Mojit IR. ArrIR's per-chunk execution model lines up
with `Chunked(C)`, where C would match a Zarr chunk edge. Do not design for this beyond
keeping the IR rules above.

## 16. Out of scope for this PoC

GPU; general reductions; broadcasting beyond scalars; integer dtypes and promotion;
ranks other than 1 (elementwise) and 3 (stencil); padded or ragged chunks; strided or
non-contiguous inputs; Python lists; in-place output; Windows and Linux testing.

## 17. Execution order

1. Set up the pixi environment and pin Mojo. Write the phase 0 smoke tests for both
   interop mechanisms and record the measurements.
2. Write a hand-written SIMD elementwise kernel with a tail test, using the chosen
   mechanism.
3. Write the frontend, IR, codegen and elementwise template, with unit tests.
4. Write the compiler, disk cache and decorator, then the elementwise integration tests
   and benchmark.
5. Add the phase 2 frontend extensions, the `mojit.array` relayout, and the block-reduce
   and stencil templates. Build the comparison harness against `chunk-stenciler-mojo`.
6. Phase 3, if time allows.
7. Write the README: install, examples, test and benchmark commands, supported syntax,
   limitations, measured results, and the interop decision with its reasons.
8. Report: files changed, commands run, test results, benchmark tables, and any API
   incompatibilities or blockers. Anything unverified is marked as unverified.

## 18. Open questions for review

1. **Block-reduce syntax.** Is the exact `reshape(...).mean(axis=(1, 3, 5))` pattern
   acceptable, or would you prefer a whitelisted intrinsic such as
   `mojit.block_mean(x, 4)`? The intrinsic is easier to parse, but it breaks the "valid
   NumPy" oracle property.
2. **Output of chunked kernels.** Should block mean over a `Chunked` input return a
   strided NumPy array, as proposed, or a `mojit.array` in a layout the caller chooses,
   so pipelines can chain without relayout?
3. **Comparison target.** Is matching `arrays.mojo` within 10% the right bar, or should
   phase 2 also target a multi-threaded version?
4. **float64 in phase 2.** The chunk-stenciler evidence is all float32. Should float64
   stencils wait until later?
