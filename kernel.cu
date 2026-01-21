#include <cuda_runtime.h>
#include <device_launch_parameters.h>

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>

#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <sstream>
#include <algorithm>
#include <chrono>
#include <iomanip>

#define CUDACHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        std::cerr << "CUDA Error: " << cudaGetErrorString(err) \
                  << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
        exit(EXIT_FAILURE); \
    } \
} while(0)

#define SHARED_BUF_SIZE 1024

using int_t = int32_t;
using idx_t = int64_t;


// Edit these values to point to other dataset / source / target.
constexpr const char* INPUT_FILE = "com-amazon.ungraph.txt"; 
constexpr int_t SOURCE_NODE = 1;       
constexpr int_t TARGET_NODE = 543182;
constexpr bool UNDIRECTED = true;

// Approach 1: each thread handles one frontier node
__global__ void kernel_bfs_expand(
    const int_t* __restrict__ d_row_offsets,
    const int_t* __restrict__ d_col_indices,
    const int_t* __restrict__ d_frontier,
    int frontier_size,
    int_t* __restrict__ d_next_frontier,
    int* __restrict__ d_next_size,
    int* __restrict__ d_visited,
    int_t* __restrict__ d_parent,
    int_t target,
    int* __restrict__ d_found
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= frontier_size) return;

    int_t u = d_frontier[tid];
    int start = d_row_offsets[u];
    int end = d_row_offsets[u + 1];

    // iterate neighbors
    for (int e = start; e < end; ++e) {
        int_t v = d_col_indices[e];

        int old = atomicExch(&d_visited[v], 1);
        if (old == 0) {
            d_parent[v] = u;
            int idx = atomicAdd(d_next_size, 1);
            d_next_frontier[idx] = v;
            if (v == target) {
                atomicExch(d_found, 1);
            }
        }
        if (atomicAdd(d_found, 0) != 0) return;
    }
}

// Approach 2: Shared Memory Collective Buffering
__global__ void kernel_bfs_expand_shared(
    const int_t* __restrict__ d_row_offsets,
    const int_t* __restrict__ d_col_indices,
    const int_t* __restrict__ d_frontier,
    int frontier_size,
    int_t* __restrict__ d_next_frontier,
    int* __restrict__ d_next_size,
    int* __restrict__ d_visited,
    int_t* __restrict__ d_parent,
    int_t target,
    int* __restrict__ d_found
) {
    __shared__ int_t shared_buf[SHARED_BUF_SIZE];
    __shared__ int shared_count;
    __shared__ int global_base_idx;

    if (threadIdx.x == 0) shared_count = 0;
    __syncthreads();

    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < frontier_size) {
        int_t u = d_frontier[tid];
        int start = d_row_offsets[u];
        int end = d_row_offsets[u + 1];

        for (int e = start; e < end; ++e) {
            int_t v = d_col_indices[e];
            if (atomicExch(&d_visited[v], 1) == 0) {
                d_parent[v] = u;
                if (v == target) atomicExch(d_found, 1);

                int local_idx = atomicAdd(&shared_count, 1);
                if (local_idx < SHARED_BUF_SIZE) {
                    shared_buf[local_idx] = v;
                }
                else {
                    int g_idx = atomicAdd(d_next_size, 1);
                    d_next_frontier[g_idx] = v;
                }
            }
            if (atomicAdd(d_found, 0) != 0) return;
        }
    }
    __syncthreads();

    if (threadIdx.x == 0 && shared_count > 0) {
        int num_to_copy = min(shared_count, SHARED_BUF_SIZE);
        global_base_idx = atomicAdd(d_next_size, num_to_copy);
    }
    __syncthreads();

    int num_to_copy = min(shared_count, SHARED_BUF_SIZE);
    for (int i = threadIdx.x; i < num_to_copy; i += blockDim.x) {
        d_next_frontier[global_base_idx + i] = shared_buf[i];
    }
}

bool read_edge_list(const std::string& filename, std::vector<std::pair<int_t, int_t>>& edges, int_t& max_node) {
    edges.clear();
    max_node = -1;
    std::ifstream ifs(filename);
    if (!ifs.is_open()) {
        std::cerr << "Cannot open file: " << filename << std::endl;
        return false;
    }
    std::string line;
    size_t lineNo = 0;
    while (std::getline(ifs, line)) {
        ++lineNo;
        if (line.empty() || line[0] == '#') continue;
        std::istringstream iss(line);
        int_t u, v;
        if (!(iss >> u >> v)) continue;
        edges.emplace_back(u, v);
        if (u > max_node) max_node = u;
        if (v > max_node) max_node = v;
        if ((lineNo & 0x7FFFF) == 0) {
            std::cerr << "\rRead lines: " << lineNo << "   edges: " << edges.size() << std::flush;
        }
    }
    std::cerr << "\rRead lines: " << lineNo << "   edges: " << edges.size() << std::endl;
    return true;
}

// Build CSR from edge list. If undirected==true, adds both directions.
void build_csr(const std::vector<std::pair<int_t, int_t>>& edges, int_t max_node, bool undirected,
    std::vector<int_t>& row_offsets, std::vector<int_t>& col_indices) {

    int_t V = max_node + 1;
    row_offsets.assign(V + 1, 0);

    for (const auto& e : edges) {
        row_offsets[e.first + 1]++;
        if (undirected) row_offsets[e.second + 1]++;
    }

    for (int_t i = 0; i < V; ++i) {
        row_offsets[i + 1] += row_offsets[i];
    }

    col_indices.assign(row_offsets[V], 0);
    std::vector<int_t> ptr(row_offsets.begin(), row_offsets.end());

    for (const auto& e : edges) {
        int_t u = e.first;
        int_t v = e.second;
        col_indices[ptr[u]++] = v;
        if (undirected) {
            col_indices[ptr[v]++] = u;
        }
    }
}

void reset_device_state(int_t V, int_t source, int* d_visited, int_t* d_parent,
    int_t* d_frontier, int* d_frontier_size, int* d_next_size, int* d_found) {
    std::vector<int> h_visited(V, 0);
    std::vector<int_t> h_parent(V, -1);
    h_visited[source] = 1;
    h_parent[source] = source;

    CUDACHECK(cudaMemcpy(d_visited, h_visited.data(), V * sizeof(int), cudaMemcpyHostToDevice));
    CUDACHECK(cudaMemcpy(d_parent, h_parent.data(), V * sizeof(int_t), cudaMemcpyHostToDevice));

    int h_start_size = 1;
    int zero = 0;
    CUDACHECK(cudaMemcpy(d_frontier, &source, sizeof(int_t), cudaMemcpyHostToDevice));
    CUDACHECK(cudaMemcpy(d_frontier_size, &h_start_size, sizeof(int), cudaMemcpyHostToDevice));
    CUDACHECK(cudaMemcpy(d_next_size, &zero, sizeof(int), cudaMemcpyHostToDevice));
    CUDACHECK(cudaMemcpy(d_found, &zero, sizeof(int), cudaMemcpyHostToDevice));
}

using bfs_kernel_t = void (*)(
    const int_t*, const int_t*, const int_t*, int,
    int_t*, int*, int*, int_t*, int_t, int*
    );

void run_bfs(
    const char* label,
    bfs_kernel_t kernel,
    int_t V,
    int_t source,
    int_t target,
    cudaDeviceProp& prop,
    int_t* d_row_offsets,
    int_t* d_col_indices,
    int_t* d_frontier,
    int_t* d_next_frontier,
    int* d_frontier_size,
    int* d_next_size,
    int* d_visited,
    int_t* d_parent,
    int* d_found
) {
    std::cout << "\n=== Running " << label << " ===\n";

    reset_device_state(
        V, source,
        d_visited, d_parent,
        d_frontier, d_frontier_size,
        d_next_size, d_found
    );

    cudaEvent_t ev_start, ev_stop;
    CUDACHECK(cudaEventCreate(&ev_start));
    CUDACHECK(cudaEventCreate(&ev_stop));

    auto host_start = std::chrono::steady_clock::now();
    CUDACHECK(cudaEventRecord(ev_start));

    int level = 0;
    int h_found = 0;
    int threads_per_block = 256;

    while (true) {
        int h_cur_frontier = 0;
        CUDACHECK(cudaMemcpy(&h_cur_frontier, d_frontier_size,
            sizeof(int), cudaMemcpyDeviceToHost));
        if (h_cur_frontier == 0) break;

        int zero = 0;
        CUDACHECK(cudaMemcpy(d_next_size, &zero, sizeof(int),
            cudaMemcpyHostToDevice));

        int blocks = (h_cur_frontier + threads_per_block - 1) / threads_per_block;
        blocks = std::min(blocks, prop.maxGridSize[0]);

        kernel << <blocks, threads_per_block >> > (
            d_row_offsets, d_col_indices,
            d_frontier, h_cur_frontier,
            d_next_frontier, d_next_size,
            d_visited, d_parent,
            target, d_found
            );
        CUDACHECK(cudaGetLastError());
        CUDACHECK(cudaDeviceSynchronize());

        CUDACHECK(cudaMemcpy(&h_found, d_found,
            sizeof(int), cudaMemcpyDeviceToHost));
        if (h_found) break;

        std::swap(d_frontier, d_next_frontier);
        CUDACHECK(cudaMemcpy(d_frontier_size, d_next_size,
            sizeof(int), cudaMemcpyDeviceToDevice));
        level++;
    }

    CUDACHECK(cudaEventRecord(ev_stop));
    CUDACHECK(cudaEventSynchronize(ev_stop));

    float gpu_ms;
    CUDACHECK(cudaEventElapsedTime(&gpu_ms, ev_start, ev_stop));
    auto host_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - host_start).count();

    std::cout << label << " GPU time: " << gpu_ms << " ms\n";
    std::cout << label << " Host time: " << host_ms << " ms\n";

    cudaEventDestroy(ev_start);
    cudaEventDestroy(ev_stop);
}


int main() {
    std::cout << "GPU BFS:\n";
    std::cout << "  input file : " << INPUT_FILE << "\n";
    std::cout << "  source     : " << SOURCE_NODE << "\n";
    std::cout << "  target     : " << TARGET_NODE << "\n";
    std::cout << "  undirected : " << (UNDIRECTED ? "true" : "false") << "\n\n";

    std::vector<std::pair<int_t, int_t>> edges;
    int_t max_node;
    if (!read_edge_list(INPUT_FILE, edges, max_node)) return 1;
    int_t V = max_node + 1;
    std::cerr << "Max node id: " << max_node << "  V = " << V << "  raw edges = " << edges.size() << "\n";

    // Build CSR
    std::vector<int_t> row_offsets;
    std::vector<int_t> col_indices;
    std::cerr << "Building CSR (undirected=" << (UNDIRECTED ? 1 : 0) << ") ...\n";
    build_csr(edges, max_node, UNDIRECTED, row_offsets, col_indices);
    edges.clear();

    size_t E = col_indices.size();
    std::cerr << "CSR built: V=" << V << " E=" << E << "\n";

    cudaDeviceProp prop;
    CUDACHECK(cudaGetDeviceProperties(&prop, 0));
    size_t totalGPU = prop.totalGlobalMem;
    std::cerr << "GPU: " << prop.name << " total global mem: " << (totalGPU >> 20) << " MB\n";

    // allocate device memory
    int_t* d_row_offsets = nullptr, * d_col_indices = nullptr;
    int_t* d_frontier = nullptr, * d_next_frontier = nullptr;
    int* d_next_size = nullptr, * d_frontier_size = nullptr;
    int* d_visited = nullptr;
    int_t* d_parent = nullptr;
    int* d_found = nullptr;

    CUDACHECK(cudaMalloc(&d_row_offsets, (V + 1) * sizeof(int_t)));
    CUDACHECK(cudaMalloc(&d_col_indices, E * sizeof(int_t)));
    CUDACHECK(cudaMalloc(&d_frontier, V * sizeof(int_t)));
    CUDACHECK(cudaMalloc(&d_next_frontier, V * sizeof(int_t)));
    CUDACHECK(cudaMalloc(&d_next_size, sizeof(int)));
    CUDACHECK(cudaMalloc(&d_frontier_size, sizeof(int)));
    CUDACHECK(cudaMalloc(&d_visited, V * sizeof(int)));
    CUDACHECK(cudaMalloc(&d_parent, V * sizeof(int_t)));
    CUDACHECK(cudaMalloc(&d_found, sizeof(int)));

    // copy CSR to device
    CUDACHECK(cudaMemcpy(d_row_offsets, row_offsets.data(), (V + 1) * sizeof(int_t), cudaMemcpyHostToDevice));
    CUDACHECK(cudaMemcpy(d_col_indices, col_indices.data(), E * sizeof(int_t), cudaMemcpyHostToDevice));

    // init visited & parent
    std::vector<int> h_visited(V, 0);
    std::vector<int_t> h_parent(V, -1);
    if (SOURCE_NODE < 0 || SOURCE_NODE >= V) {
        std::cerr << "ERROR: SOURCE_NODE out of bounds (0.." << (V - 1) << ")\n";
        return 1;
    }
    if (TARGET_NODE < 0 || TARGET_NODE >= V) {
        std::cerr << "ERROR: TARGET_NODE out of bounds (0.." << (V - 1) << ")\n";
        return 1;
    }
    h_visited[SOURCE_NODE] = 1;
    h_parent[SOURCE_NODE] = SOURCE_NODE;

    CUDACHECK(cudaMemcpy(d_visited, h_visited.data(), V * sizeof(int), cudaMemcpyHostToDevice));
    CUDACHECK(cudaMemcpy(d_parent, h_parent.data(), V * sizeof(int_t), cudaMemcpyHostToDevice));

    // init frontier: host -> device
    std::vector<int_t> h_front(V);
    h_front[0] = SOURCE_NODE;
    int h_front_size = 1;
    CUDACHECK(cudaMemcpy(d_frontier, h_front.data(), sizeof(int_t), cudaMemcpyHostToDevice));
    CUDACHECK(cudaMemcpy(d_frontier_size, &h_front_size, sizeof(int), cudaMemcpyHostToDevice));
    int zero_int = 0;
    CUDACHECK(cudaMemcpy(d_next_size, &zero_int, sizeof(int), cudaMemcpyHostToDevice));
    CUDACHECK(cudaMemcpy(d_found, &zero_int, sizeof(int), cudaMemcpyHostToDevice));

    // Prepare GPU timing
    cudaEvent_t ev_start, ev_stop;
    CUDACHECK(cudaEventCreate(&ev_start));
    CUDACHECK(cudaEventCreate(&ev_stop));
    CUDACHECK(cudaEventRecord(ev_start));

    // host timing
    auto host_start = std::chrono::steady_clock::now();

    // BFS main loop
    int level = 0;
    int h_found = 0;
    int threads_per_block = 256;

    run_bfs(
        "Approach 1: Global atomic push",
        kernel_bfs_expand,
        V, SOURCE_NODE, TARGET_NODE,
        prop,
        d_row_offsets, d_col_indices,
        d_frontier, d_next_frontier,
        d_frontier_size, d_next_size,
        d_visited, d_parent, d_found
    );

    run_bfs(
        "Approach 2: Shared-buffer push",
        kernel_bfs_expand_shared,
        V, SOURCE_NODE, TARGET_NODE,
        prop,
        d_row_offsets, d_col_indices,
        d_frontier, d_next_frontier,
        d_frontier_size, d_next_size,
        d_visited, d_parent, d_found
    );


    CUDACHECK(cudaEventRecord(ev_stop));
    CUDACHECK(cudaEventSynchronize(ev_stop));
    float gpu_ms = 0.0f;
    CUDACHECK(cudaEventElapsedTime(&gpu_ms, ev_start, ev_stop));
    auto host_end = std::chrono::steady_clock::now();
    auto host_ms = std::chrono::duration_cast<std::chrono::milliseconds>(host_end - host_start).count();

    std::cout << std::fixed << std::setprecision(3);
    std::cout << "GPU kernels elapsed: " << (gpu_ms / 1000.0f) << " s (" << gpu_ms << " ms)\n";
    std::cout << "Host elapsed: " << (host_ms / 1000.0) << " s (" << host_ms << " ms)\n";

    // if found, reconstruct path on host
    CUDACHECK(cudaMemcpy(&h_found, d_found, sizeof(int), cudaMemcpyDeviceToHost));
    if (h_found) {
        std::vector<int_t> h_parent_copy(V);
        CUDACHECK(cudaMemcpy(h_parent_copy.data(), d_parent, V * sizeof(int_t), cudaMemcpyDeviceToHost));
        std::vector<int_t> path;
        int_t cur = TARGET_NODE;
        int safety = 0;
        while (true) {
            path.push_back(cur);
            if (cur == SOURCE_NODE) break;
            int_t p = h_parent_copy[cur];
            if (p == -1) {
                std::cerr << "Parent chain broken.\n";
                break;
            }
            cur = p;
            if (++safety > V) {
                std::cerr << "Path reconstruction loop. abort.\n";
                break;
            }
        }
        std::reverse(path.begin(), path.end());
        std::cout << "Path length (hops): " << (path.size() - 1) << "\n";
        size_t printN = path.size();
        if (printN > 200) {
            std::cout << "Path (first 100 nodes): ";
            for (size_t i = 0; i < 100; ++i) std::cout << path[i] << (i + 1 < 100 ? " " : "\n");
            std::cout << " ... (total nodes: " << path.size() << ")\n";
        }
        else {
            std::cout << "Path: ";
            for (size_t i = 0; i < path.size(); ++i) {
                if (i) std::cout << " -> ";
                std::cout << path[i];
            }
            std::cout << "\n";
        }
    }
    else {
        std::cout << "Target not reachable from source (not found).\n";
    }

    // cleanup
    cudaFree(d_row_offsets);
    cudaFree(d_col_indices);
    cudaFree(d_frontier);
    cudaFree(d_next_frontier);
    cudaFree(d_next_size);
    cudaFree(d_frontier_size);
    cudaFree(d_visited);
    cudaFree(d_parent);
    cudaFree(d_found);

    cudaEventDestroy(ev_start);
    cudaEventDestroy(ev_stop);

    return 0;
}
