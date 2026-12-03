# mojit

> [!WARNING]
> Heads up: this is an experiment, and I'm building it with a lot of help from an AI coding assistant. I'm steering
> it closely and reading what comes out, but when you move this fast stuff gets missed. So take any claims about
> what works (and especially how fast it is) with a pinch of salt until there are tests and benchmarks to back
> them up. I'll take this warning down once I actually trust the code.

**Mojit:** a restricted Python numerical JIT that generates specialised Mojo kernels, separating the logical
computation from its physical schedule (dtype, SIMD, threading, memory layout, chunk size).

> **Status: design phase.** There is no code yet. The current spec is [`mojit.md`](mojit.md) (draft v2);
> the original is kept in [`mojit-v1.md`](mojit-v1.md) for comparison.

## Planned phases

| Phase | Deliverable |
|---|---|
| 0 | Mojo ↔ Python interop smoke test (zero-copy buffers, measured call overhead and compile time) |
| 1 | `@mojit.jit` fused SIMD elementwise kernels, float32/float64, optional threading |
| 2 | Shape-specialised 3D stencils and block reductions over strided and chunked layouts, benchmarked against hand-written Mojo |
| 3 | Autotuning of chunk size and unroll (stretch) |

See [`mojit.md`](mojit.md) for the full contract, test plan and open questions.
