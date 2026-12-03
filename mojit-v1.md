# Mojit — Python JIT compiler targeting specialised Mojo kernels

## Instructions for Codex

Build a minimal working implementation of **Mojit** (package name `mojit`), a Python-facing, runtime-specialising numerical compiler targeting Mojo. Start with a working end-to-end vertical slice rather than implementing the entire roadmap. Inspect the repository and installed Python/Mojo versions first. Check the version-matched Mojo standard library and Python interop documentation; the example APIs below are illustrative, not verified against an installed compiler. Prefer working code and tests over preserving example syntax. Do not silently fall back to NumPy when compilation fails.

## 1. Vision

Mojit is a restricted Python numerical JIT, similar in spirit to Numba, with Mojo as its code-generation backend. It should separate the logical computation from physical execution strategy: dtype specialisation, SIMD, loop unrolling, tiling, traversal order, custom memory layouts, fusion and eventually CPU/GPU targeting and autotuning.

It is explicitly **not** a general Python-to-Mojo transpiler. Parse a small, documented subset of Python, lower it into a numerical expression IR, and instantiate reusable Mojo kernel templates. Delegate instruction selection, register allocation and native compilation to Mojo.

Long term, Mojit could serve as a physical execution backend for ArrIR, but keep the projects independent initially.

## 2. User-facing API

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
result = transform(x, y)
```

First invocation generates and compiles a specialised Mojo module, then executes it. Later compatible calls reuse the compiled callable. The output is a NumPy array.

Future API (not MVP requirements):

```python
@mojit.jit(vectorize=True, tile=(4, 4, 4), layout="blocked",
           fuse=True, target="cpu")
def transform(x, y):
    return x * 2.0 + y * 3.0
```

## 3. Architecture

```mermaid
flowchart TD
    A[Decorated Python function] --> B[Python AST]
    B --> C[Validate and lower to expression IR]
    C --> D[Optimise and fuse]
    E[Runtime argument descriptors] --> F[Physical specialisation]
    D --> F
    F --> G[Render Mojo kernel template]
    G --> H[Compile and import native module]
    H --> I[Cache callable]
    I --> J[Execute over native buffers]
```

Keep frontend, semantic IR, physical planning, code generation, compilation/cache, and execution separate. For the first version, a handful of immutable expression nodes or validated AST nodes suffice. Do not overengineer a general compiler framework.

## 4. MVP contract

- Python functions defined in source files, with positional array arguments, simple local assignments and one return expression.
- One-dimensional, equal-length, C-contiguous, native-endian NumPy `float64` arrays; CPU only.
- Elementwise addition, subtraction, multiplication; finite numeric literals and unary minus. No broadcasting other than scalar literals, reductions, loops, arbitrary calls, globals, closures or side effects.
- Optional support for Python lists by explicitly converting to a native contiguous buffer; document copy overhead and return ndarray, not list. Python lists contain pointers to boxed objects and cannot be reinterpreted as a contiguous float buffer.
- Prefer strict validation of NumPy arrays rather than silently casting unsupported dtypes or layouts. If conversion is offered, make it explicit.
- Fuse intermediate expressions into a single loop, with no temporary full-sized arrays.
- Use hardware-appropriate SIMD and correct tail processing for arbitrary lengths, including zero.
- Python allocates the result buffer; Mojo borrows input/output memory where the installed interop API supports it. Keep owning Python references alive throughout execution.
- Compile once per compatible signature; do not key on exact length for generic elementwise kernels.
- Clear errors for unsupported syntax, incompatible shapes, compile failures and missing toolchain.
- Document that cold compilation and warm execution are distinct.

## 5. Suggested project layout

```text
pyproject.toml
README.md
src/mojit/
  __init__.py
  decorator.py
  frontend.py
  ir.py
  codegen.py
  compiler.py
  templates/
    elementwise.mojo.tmpl
tests/
  test_frontend.py
  test_codegen.py
  test_jit.py
benchmarks/
  elementwise.py
examples/
  basic.py
```

Adjust to the existing repo. Use minimal dependencies (NumPy and the appropriate Mojo toolchain/package); use pytest for tests.

## 6. Frontend and fusion

Use `inspect.getsource`, `textwrap.dedent` and `ast.parse`. Validate the entire supported function structure before generating anything. Reject unsupported decorators/annotations only where they affect semantics; never evaluate arbitrary user AST nodes or interpolate unvalidated strings into generated source. Handle unavailable source with a useful error.

Example logical expression:

```python
def transform(x, y):
    a = x * 2.0
    b = y * 3.0
    return a + b
```

```text
Add(Multiply(Input(0), Constant(2.0)),
    Multiply(Input(1), Constant(3.0)))
```

A tiny illustrative lowering algorithm (production code should also validate signatures, statement order and literals, handle unary minus, and use IR nodes rather than strings if useful):

```python
import ast
import inspect
import textwrap

OPS = {ast.Add: '+', ast.Sub: '-', ast.Mult: '*'}

def lower_expression(node, env):
    match node:
        case ast.Name(id=name):
            return env[name]
        case ast.Constant(value=value) if type(value) in (int, float):
            return repr(float(value))
        case ast.BinOp(left=lhs, op=op, right=rhs):
            left = lower_expression(lhs, env)
            right = lower_expression(rhs, env)
            return f'({left} {OPS[type(op)]} {right})'
        case _:
            raise NotImplementedError(ast.dump(node))

def lower_function(func):
    tree = ast.parse(textwrap.dedent(inspect.getsource(func))).body[0]
    args = [arg.arg for arg in tree.args.args]
    env = {name: f'v_{i}' for i, name in enumerate(args)}
    for stmt in tree.body:
        match stmt:
            case ast.Assign(targets=[ast.Name(id=name)], value=value):
                env[name] = lower_expression(value, env)
            case ast.Return(value=value):
                return args, lower_expression(value, env)
            case _:
                raise NotImplementedError(ast.dump(stmt))
    raise ValueError('No return expression')
```

This yields `((v_0 * 2.0) + (v_1 * 3.0))`. Consider emitting local SIMD values in SSA/topological order instead of recursively duplicating shared subexpressions. Do not reassociate floating-point operations or enable fast-math by default. Define and test the floating-point contraction policy; FMA can change rounding relative to eager NumPy.

## 7. Mojo kernel generation and Python interop

Investigate the installed version of `mojo.importer` and its support for compiling/importing `.mojo` files as Python modules, plus the standard library NumPy interoperability helpers `from_numpy_array` and `from_numpy_tensor`. Confirm module registration, buffer access, pointer lifetime and SIMD syntax with a standalone smoke test before implementing the decorator. If import-based compilation is unavailable, investigate the supported native extension build path for that version; document the chosen mechanism.

Useful starting points: [Mojo documentation](https://docs.modular.com/mojo/), [Mojo standard library](https://docs.modular.com/mojo/stdlib/), [Modular repository](https://github.com/modular/modular).

Illustrative generated kernel, **not guaranteed to compile as written** (verify imports, argument ownership, pointer types, `vectorize` signature, NumPy helper methods, and module registration):

```mojo
from std.python import PythonObject
from std.python.numpy import from_numpy_array
from std.algorithm.functional import vectorize
from std.sys import simd_width_of

def execute(x: PythonObject, y: PythonObject, out: PythonObject) raises -> PythonObject:
    var output = out
    var a = from_numpy_array[.float64](x)
    var b = from_numpy_array[.float64](y)
    var c = from_numpy_array[.float64](output)
    var ap = a.unsafe_ptr()
    var bp = b.unsafe_ptr()
    var cp = c.unsafe_ptr()
    comptime W = simd_width_of[DType.float64]()

    @parameter
    def body[width: Int](i: Int):
        var v_0 = (ap + i).load[width=width]()
        var v_1 = (bp + i).load[width=width]()
        var result = ((v_0 * 2.0) + (v_1 * 3.0))
        (cp + i).store[width=width](result)

    vectorize[W](len(a), body)
    return output
```

Generate argument lists and loads from input count; use hygienic internal identifiers. Append the installed version's required Python module registration and export `execute`. Handle unaligned buffers using appropriate loads or validated alignment. If the vectorisation helper does not handle the tail, implement a scalar remainder loop. Never access beyond array bounds.

Prefer a reusable template library over whole-program textual translation. Initially the generated expression, loads, signature, and module name are enough. Later generic Mojo kernels may accept compile-time dtype, SIMD width, unroll factor, operation, layout and tile dimensions.

## 8. Runtime compilation and caching

The decorator should conceptually do the following:

```python
import functools
import numpy as np

def jit(func):
    args, expression = lower_function(func)
    cache = {}

    @functools.wraps(func)
    def wrapper(*inputs):
        if len(inputs) != len(args):
            raise ValueError('Incorrect argument count')
        arrays = tuple(validate_array(x) for x in inputs)
        shape = arrays[0].shape
        if len(shape) != 1 or any(x.shape != shape for x in arrays):
            raise ValueError('Expected equal-length 1D arrays')
        key = tuple(x.dtype.str for x in arrays)
        if key not in cache:
            cache[key] = compile_kernel(expression=expression,
                                        nargs=len(args), signature=key)
        output = np.empty_like(arrays[0])
        cache[key](*arrays, output)
        return output
    return wrapper
```

Implement `validate_array` and `compile_kernel`; this sketch intentionally omits them. Reject zero-argument functions and unsupported keyword usage, or implement correct signature binding.

Compilation steps:
1. Compute a stable content hash covering canonical expression, signature, template/codegen version, compiler version, target and relevant options.
2. Generate a uniquely named module and write source to a controlled build directory.
3. Compile and import using the verified toolchain mechanism. Capture useful diagnostics and preserve source on failure.
4. Cache the callable in memory; ensure module naming avoids collisions. Add persistent artifact caching later if necessary.
5. Execute against validated buffers. Consider locking compilation per key if concurrent calls are supported.

This is runtime source compilation rather than an embedded low-latency machine-code JIT. Be explicit about this distinction.

Future cache key:

```python
@dataclass(frozen=True)
class KernelSignature:
    expression_hash: str
    dtypes: tuple
    rank: int
    layouts: tuple
    target: str
    cpu_features: str
    compiler_version: str
    optimization_parameters: tuple
```

Include Python/native ABI and template version for persistent native artifacts. Shape specialisation should be opt-in where worthwhile.

## 9. Performance hypothesis and benchmarking

For 10 million float64 elements, `x * 2.0 + y * 3.0` in ordinary eager NumPy performs two multiplication passes and an addition pass. Each multiplication reads and writes 80 MB, and the addition reads 160 MB and writes 80 MB. Total logical buffer traffic is 560 MB; intermediate allocation is 160 MB. The fused kernel reads two inputs and writes one result, for 240 MB total logical buffer traffic and no full-sized temporary arrays. This is a theoretical 57% traffic reduction, not a measured DRAM traffic or runtime claim.

NumPy already uses SIMD; fusion and memory traffic are the primary expected gains. Actual performance depends on cache, memory bandwidth, thread count, allocation, compiler settings and input conversion.

Benchmark eager NumPy, Mojit warm and cold, and optionally NumExpr and Numba. Use several sizes spanning cache-resident to memory-bound workloads, including 10^3, 10^5, 10^6 and 10^7. Verify correctness before timing; use repeated measurements and report median, environment, dtype, compiler version, threads and whether allocation is included. Separate compile time and any list conversion from warm execution. Compare single-threaded fairly; label multithreaded runs. Do not assert a speedup until measured.

## 10. Tests and acceptance criteria

- Frontend accepts the example and rejects unsupported statements, calls, globals, unknown identifiers and unsupported argument structures.
- Codegen deterministic; generated module names safe and distinct for distinct expressions/options.
- Integration smoke test compiles/imports and executes a real Mojo kernel; tests must clearly identify missing toolchain rather than masquerade as passing integration tests.
- Results agree with NumPy for random values, negative values, zero, special floating-point values under the documented semantics, and lengths 0, 1, 3, 7, 16, 17, 1025 and a large odd length.
- Reject unequal shapes, wrong rank, dtype and noncontiguous input under the strict contract.
- Inputs unmodified; output has correct dtype/shape and independent storage.
- Same signature across different lengths compiles once; different expressions do not collide.
- Inspect generated source to establish one fused loop and SIMD loads/stores; optionally inspect native assembly if supported.
- README contains reproducible install, example, test and benchmark commands, supported syntax, limitations and measured results (if available).

## 11. Future physical planning: layouts, tiles, stencils

Separate logical operation from physical strategy:

| Logical operation | Physical parameters |
|---|---|
| Elementwise | SIMD width, unroll |
| Reduction | Accumulator count, tree strategy |
| Matrix multiplication | Tile dimensions |
| Stencil | Tile shape, halo, layout |
| Transpose | Traversal order |
| Fused expression | Loop unrolling and scheduling |

Ordinary NumPy strides cannot represent arbitrary blocked layouts. A future Mojit array wrapper may own a native contiguous physical buffer plus logical shape and layout descriptor.

```python
x = mojit.array(data, layout=mojit.Blocked(4, 4, 4))

@mojit.jit
def stencil(x):
    return (x[1:-1, 1:-1, 1:-1] +
            x[:-2, 1:-1, 1:-1] +
            x[2:, 1:-1, 1:-1]) / 3.0
```

For 3D blocked storage, map logical indices `(i,j,k)` into a tile index and an intra-tile offset. For padded row-major tiles `(Bx, By, Bz)`, the offset is:

```text
tile = ((i // Bx) * Ty + j // By) * Tz + k // Bz
inner = ((i % Bx) * By + j % By) * Bz + k % Bz
offset = tile * Bx * By * Bz + inner
```

Here `Ty` and `Tz` are ceiling-divided tile counts. Define padding/edge semantics and bounds explicitly. A 4x4x4 float64 tile occupies 512 bytes, not one 64-byte cache line. Blocked layout may help multidimensional neighbourhood access but hurt contiguous streaming or incur conversion costs. Benchmark against normal row-major layout. Start with tiled traversal on ordinary NumPy buffers before introducing custom storage. Layout conversion must be amortised across repeated operations.

## 12. Autotuning and later targets

```python
@mojit.jit(autotune={"tile_size": [16, 32, 64, 128],
                     "unroll": [1, 2, 4, 8]})
def transform(x, y):
    return x * 2.0 + y * 3.0
```

Compile candidate variants, validate numerical results, benchmark representative workloads, cache winners for relevant hardware and shape classes. Control compile budget and avoid tuning trivial kernels unnecessarily. Later lower the same logical IR to GPU-specific execution templates; do not assume CPU pointer kernels automatically become GPU kernels.

## 13. Roadmap

| Milestone | Deliverable |
|---|---|
| 0.1 | AST to generated Mojo module, callable from Python |
| 0.2 | Fused SIMD elementwise kernels (include in first MVP) |
| 0.3 | Dtype inference and specialisation |
| 0.4 | Rank, strides, broadcasting and shape inference |
| 0.5 | Tiled execution and custom physical layouts |
| 0.6 | Reductions, stencils and loop transformations |
| 0.7 | Autotuning and persistent cache |
| 0.8 | GPU backend |

Related systems: Numba (Python numerical JIT), NumExpr (fused expressions), JAX/XLA (tracing and graph compilation), Triton (specialised kernels), Halide (algorithm/schedule separation), TVM (tensor compilation and tuning). Mojit's differentiator is a Python frontend with Mojo source generation and explicit physical layout/scheduling experimentation. These are design goals, not established advantages over existing compilers.

## 14. Execution order for this coding session

1. Inspect existing repo and toolchain. Establish exact working Mojo/Python interop with a minimal hand-written scalar kernel.
2. Implement a standalone SIMD version and verify tail correctness.
3. Implement the restricted frontend and deterministic template generator.
4. Implement the compiler/importer and cache, then the `@mojit.jit` decorator.
5. Add tests, benchmark and README. Run everything that the environment permits.
6. Report files changed, exact commands run, test results, benchmark results if measured, and any blockers or API incompatibilities. If Mojo is unavailable, complete the Python frontend and codegen tests, clearly mark native integration as unverified, and provide exact next steps rather than claiming it works.

Stop at a small, understandable, end-to-end implementation. Do not implement the entire roadmap in the initial session.
