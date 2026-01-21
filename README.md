# GPU BFS (CUDA)

This repository contains a GPU implementation of Breadth-First Search (BFS) in CUDA with two expansion approaches:

- **Approach 1 — Global atomic push**  
  Each GPU thread expands one (or several) frontier nodes and uses device-wide atomics to append newly discovered neighbors into a global next-frontier queue.

- **Approach 2 — Shared-buffer push**  
  Threads in each block accumulate discovered neighbors in a per-block shared buffer. When the buffer is full or when expansion finishes, the block copies the shared buffer to the global next-frontier in one atomic reservation. This reduces contention on global atomics compared to Approach 1.

Both approaches use `atomicExch(&d_visited[v], 1)` to guarantee each vertex is discovered only once. When a neighbor is discovered the kernel writes `d_parent[v] = u` so the host can reconstruct a shortest path if a `TARGET_NODE` is found.

---

## Files

- `kernel.cu` — CUDA BFS implementation (read edges, build CSR, allocate device memory, run kernels, reconstruct path).
- `com-amazon.ungraph.txt.*.gz` — **(dataset attached)** compressed text file with edge list (SNAP format / comments supported). **Decompress before running.**

---

## Dataset note

The repository includes the dataset as a compressed `.txt.gz` file. **Decompress** before running:

```bash
gzip -d com-amazon.ungraph.txt.gz
# or
gunzip com-amazon.ungraph.txt.gz
```
