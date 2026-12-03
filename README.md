# mojit

> [!WARNING]
> This is a **work in progress**, and is being built with aggressive Claude Opus 5.5 usage. Claims about functionality
> may be overstated.
> Proceed with caution when using (whilst this warning is still up. I'll get rid of it once I'm confident in the codebase).
> P.S - This is not completely unread AI nonsense. I'm driving the AI pretty closely - but be warned that when you go this fast, things
> get missed and/or overlooked.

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
