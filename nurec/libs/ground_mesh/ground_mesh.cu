// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "utils.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cmath>
#include <cstdint>
#include <cub/block/block_reduce.cuh>
#include <limits>

namespace {

// Portable one-dimensional CUDA grid limit; grid-stride kernels cover larger inputs.
inline constexpr int THREADS_PER_BLOCK       = 256;
inline constexpr int MAX_GRID_STRIDE_BLOCKS  = 65535;
inline constexpr float PI                    = 3.14159265358979323846f;
inline constexpr float HALF                  = 0.5f;
inline constexpr float ONE                   = 1.0f;
inline constexpr float NORM_EPSILON          = 1.0e-8f;
inline constexpr float BBOX_PAD_SCALE        = 1.0e-4f;
inline constexpr float RAD_TO_DEG            = 180.0f / PI;
inline constexpr float DEG_TO_RAD            = PI / 180.0f;
inline constexpr int PACK_INFO_COLUMNS       = 6;
inline constexpr int POINT_START_COLUMN      = 0;
inline constexpr int POINT_COUNT_COLUMN      = 1;
inline constexpr int HYPOTHESIS_START_COLUMN = 2;
inline constexpr int HYPOTHESIS_COUNT_COLUMN = 3;
inline constexpr int EVAL_START_COLUMN       = 4;
inline constexpr int EVAL_COUNT_COLUMN       = 5;

// The block size is a compile-time parameter, so the scoring kernels that reduce with this type
// must be launched with exactly THREADS_PER_BLOCK threads per block.
using BlockReduce = cub::BlockReduce<float, THREADS_PER_BLOCK>;

constexpr int blocks_for(const int64_t n) {
    return static_cast<int>((n + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK);
}

constexpr int grid_stride_blocks_for(const int64_t n) {
    const int64_t blocks = n / THREADS_PER_BLOCK + static_cast<int64_t>(n % THREADS_PER_BLOCK != 0);
    return static_cast<int>(blocks < MAX_GRID_STRIDE_BLOCKS ? blocks : MAX_GRID_STRIDE_BLOCKS);
}

void check_same_device(const torch::Tensor& primary, const torch::Tensor& tensor, const char* name) {
    TORCH_CHECK(tensor.device() == primary.device(), name, " must be on the same CUDA device as the primary tensor");
}

__global__ void accumulate_grid_kernel(
    const float* __restrict__ points,
    const uint8_t* __restrict__ colors,
    float* __restrict__ z_sums,
    float* __restrict__ color_sums,
    int* __restrict__ counts,
    int64_t n_points,
    int width,
    int height,
    float min_x,
    float min_y,
    float inv_cell_size) {
    const int64_t idx = threadIdx.x + static_cast<int64_t>(blockIdx.x) * blockDim.x;
    if (idx >= n_points) {
        return;
    }

    const float x = points[idx * 3 + 0];
    const float y = points[idx * 3 + 1];
    const float z = points[idx * 3 + 2];

    int cx = static_cast<int>(floorf((x - min_x) * inv_cell_size));
    int cy = static_cast<int>(floorf((y - min_y) * inv_cell_size));
    cx     = max(0, min(width - 1, cx));
    cy     = max(0, min(height - 1, cy));

    const int cell = cy * width + cx;
    atomicAdd(&counts[cell], 1);
    atomicAdd(&z_sums[cell], z);

    if (colors != nullptr) {
        atomicAdd(&color_sums[cell * 3 + 0], static_cast<float>(colors[idx * 3 + 0]));
        atomicAdd(&color_sums[cell * 3 + 1], static_cast<float>(colors[idx * 3 + 1]));
        atomicAdd(&color_sums[cell * 3 + 2], static_cast<float>(colors[idx * 3 + 2]));
    }
}

__global__ void build_vertices_kernel(
    const int64_t* __restrict__ occupied_ids,
    const int* __restrict__ counts,
    const float* __restrict__ z_sums,
    const float* __restrict__ color_sums,
    float* __restrict__ vertices,
    uint8_t* __restrict__ vertex_colors,
    int* __restrict__ cell_to_vertex,
    int64_t n_vertices,
    int width,
    float min_x,
    float min_y,
    float cell_size) {
    const int64_t idx = threadIdx.x + static_cast<int64_t>(blockIdx.x) * blockDim.x;
    if (idx >= n_vertices) {
        return;
    }

    const int cell  = static_cast<int>(occupied_ids[idx]);
    const int count = max(counts[cell], 1);
    const int cx    = cell % width;
    const int cy    = cell / width;

    vertices[idx * 3 + 0] = cell_size * (static_cast<float>(cx) + HALF) + min_x;
    vertices[idx * 3 + 1] = cell_size * (static_cast<float>(cy) + HALF) + min_y;
    vertices[idx * 3 + 2] = z_sums[cell] / static_cast<float>(count);
    cell_to_vertex[cell]  = static_cast<int>(idx);

    if (vertex_colors != nullptr) {
        vertex_colors[idx * 3 + 0] = static_cast<uint8_t>(color_sums[cell * 3 + 0] / static_cast<float>(count));
        vertex_colors[idx * 3 + 1] = static_cast<uint8_t>(color_sums[cell * 3 + 1] / static_cast<float>(count));
        vertex_colors[idx * 3 + 2] = static_cast<uint8_t>(color_sums[cell * 3 + 2] / static_cast<float>(count));
    }
}

// Occupancy bitmasks: row words (bit = x) laid out [y][x / 32], column words (bit = y) laid out [y / 32][x].
// Launched with 32x32 thread blocks over 32x32 cell tiles.
__global__ void occupancy_bits_kernel(
    const int* __restrict__ counts,
    uint32_t* __restrict__ row_bits,
    uint32_t* __restrict__ col_bits,
    int width,
    int height,
    int words_x,
    int min_points_per_cell) {
    __shared__ uint8_t tile[32][33];
    const int x            = blockIdx.x * 32 + threadIdx.x;
    const int y            = blockIdx.y * 32 + threadIdx.y;
    const bool occupied    = x < width && y < height && counts[y * width + x] >= min_points_per_cell;
    const uint32_t row_bit = __ballot_sync(~0u, occupied);
    if (threadIdx.x == 0 && y < height) {
        row_bits[y * words_x + blockIdx.x] = row_bit;
    }
    tile[threadIdx.y][threadIdx.x] = occupied;
    __syncthreads();
    const uint32_t col_bit = __ballot_sync(~0u, tile[threadIdx.x][threadIdx.y] != 0);
    const int col          = blockIdx.x * 32 + threadIdx.y;
    if (threadIdx.x == 0 && col < width) {
        col_bits[blockIdx.y * width + col] = col_bit;
    }
}

// Nearest set bit strictly before / after position p in a bit string whose words are stride apart.
__device__ __forceinline__ int find_prev_bit(const uint32_t* bits, int stride, int p) {
    int word      = p >> 5;
    uint32_t mask = bits[word * stride] & ((1u << (p & 31)) - 1u);
    while (mask == 0) {
        if (--word < 0) {
            return -1;
        }
        mask = bits[word * stride];
    }
    return (word << 5) + 31 - __clz(mask);
}

__device__ __forceinline__ int find_next_bit(const uint32_t* bits, int stride, int p, int n_words) {
    int word      = p >> 5;
    uint32_t mask = bits[word * stride] & ~((2u << (p & 31)) - 1u);
    while (mask == 0) {
        if (++word >= n_words) {
            return -1;
        }
        mask = bits[word * stride];
    }
    return (word << 5) + __ffs(mask) - 1;
}

// Adds an occupied cell's mean to a hole's fill sums; the first bracket assigns. The _rn intrinsics
// keep the product and the sum separately rounded, as in the serial scans this replaces.
__device__ __forceinline__ void add_bracket(
    const int* counts,
    const float* z_sums,
    const float* color_sums,
    int source,
    int cell,
    bool first,
    float* fill_z_sums,
    float* fill_color_sums,
    int* fill_weight_sums) {
    const float inv_count = ONE / static_cast<float>(counts[source]);
    const float z         = __fmul_rn(z_sums[source], inv_count);
    fill_z_sums[cell]     = first ? z : __fadd_rn(fill_z_sums[cell], z);
    fill_weight_sums[cell] += 1;
    if (fill_color_sums != nullptr) {
        for (int channel = 0; channel < 3; ++channel) {
            const float color = __fmul_rn(color_sums[source * 3 + channel], inv_count);
            float& sum        = fill_color_sums[cell * 3 + channel];
            sum               = first ? color : __fadd_rn(sum, color);
        }
    }
}

// One thread per cell. An empty cell is fillable with enough occupied neighbors, or when occupied
// cells bracket it on both axes; bracket fills sum the nearest occupied cell means.
__global__ void mark_hole_fill_kernel(
    const int* __restrict__ counts,
    const float* __restrict__ z_sums,
    const float* __restrict__ color_sums,
    const uint32_t* __restrict__ row_bits,
    const uint32_t* __restrict__ col_bits,
    uint8_t* __restrict__ fillable,
    float* __restrict__ fill_z_sums,
    float* __restrict__ fill_color_sums,
    int* __restrict__ fill_weight_sums,
    int width,
    int height,
    int words_x,
    int words_y,
    int min_points_per_cell,
    int hole_fill_min_neighbors) {
    const int x = threadIdx.x + blockIdx.x * blockDim.x;
    const int y = threadIdx.y + blockIdx.y * blockDim.y;
    if (x >= width || y >= height) {
        return;
    }
    const int cell = y * width + x;
    if (counts[cell] >= min_points_per_cell) {
        return;
    }

    if (hole_fill_min_neighbors > 0) {
        int neighbors = 0;
        for (int dy = -1; dy <= 1; ++dy) {
            const int ny = y + dy;
            if (ny < 0 || ny >= height) {
                continue;
            }
            for (int dx = -1; dx <= 1; ++dx) {
                if (dx == 0 && dy == 0) {
                    continue;
                }
                const int nx = x + dx;
                if (nx < 0 || nx >= width) {
                    continue;
                }
                neighbors += counts[ny * width + nx] >= min_points_per_cell ? 1 : 0;
            }
        }
        if (neighbors >= hole_fill_min_neighbors) {
            fillable[cell] = 1;
        }
    }

    const uint32_t* row = row_bits + y * words_x;
    const uint32_t* col = col_bits + x;
    const int left      = find_prev_bit(row, 1, x);
    if (left < 0) {
        return;
    }
    add_bracket(counts, z_sums, color_sums, y * width + left, cell, true, fill_z_sums, fill_color_sums, fill_weight_sums);
    const int right = find_next_bit(row, 1, x, words_x);
    if (right < 0) {
        return;
    }
    add_bracket(counts, z_sums, color_sums, y * width + right, cell, false, fill_z_sums, fill_color_sums, fill_weight_sums);
    const int up = find_prev_bit(col, width, y);
    if (up < 0) {
        return;
    }
    add_bracket(counts, z_sums, color_sums, up * width + x, cell, false, fill_z_sums, fill_color_sums, fill_weight_sums);
    const int down = find_next_bit(col, width, y, words_y);
    if (down < 0) {
        return;
    }
    add_bracket(counts, z_sums, color_sums, down * width + x, cell, false, fill_z_sums, fill_color_sums, fill_weight_sums);
    fillable[cell] = 1;
}

__global__ void build_filled_vertices_kernel(
    const int64_t* __restrict__ filled_ids,
    const int* __restrict__ counts,
    const float* __restrict__ z_sums,
    const float* __restrict__ color_sums,
    const float* __restrict__ fill_z_sums,
    const float* __restrict__ fill_color_sums,
    const int* __restrict__ fill_weight_sums,
    float* __restrict__ vertices,
    uint8_t* __restrict__ vertex_colors,
    int* __restrict__ cell_to_vertex,
    int64_t n_filled,
    int64_t first_filled_vertex,
    int width,
    int height,
    int min_points_per_cell,
    float min_x,
    float min_y,
    float cell_size) {
    const int64_t idx = threadIdx.x + static_cast<int64_t>(blockIdx.x) * blockDim.x;
    if (idx >= n_filled) {
        return;
    }

    const int cell = static_cast<int>(filled_ids[idx]);
    const int cx   = cell % width;
    const int cy   = cell / width;

    float z                   = 0.0f;
    float color0              = 0.0f;
    float color1              = 0.0f;
    float color2              = 0.0f;
    const int fill_weight_sum = fill_weight_sums != nullptr ? fill_weight_sums[cell] : 0;
    if (fill_weight_sum > 0) {
        const float inv_weight_sum = ONE / static_cast<float>(fill_weight_sum);
        z                          = fill_z_sums[cell] * inv_weight_sum;
        if (vertex_colors != nullptr) {
            color0 = fill_color_sums[cell * 3 + 0] * inv_weight_sum;
            color1 = fill_color_sums[cell * 3 + 1] * inv_weight_sum;
            color2 = fill_color_sums[cell * 3 + 2] * inv_weight_sum;
        }
    } else {
        float z_sum      = 0.0f;
        float color_sum0 = 0.0f;
        float color_sum1 = 0.0f;
        float color_sum2 = 0.0f;
        int neighbors    = 0;
        for (int dy = -1; dy <= 1; ++dy) {
            const int ny = cy + dy;
            if (ny < 0 || ny >= height) {
                continue;
            }
            for (int dx = -1; dx <= 1; ++dx) {
                if (dx == 0 && dy == 0) {
                    continue;
                }
                const int nx = cx + dx;
                if (nx < 0 || nx >= width) {
                    continue;
                }
                const int neighbor = ny * width + nx;
                const int count    = counts[neighbor];
                if (count < min_points_per_cell) {
                    continue;
                }
                const float inv_count = ONE / static_cast<float>(count);
                z_sum += z_sums[neighbor] * inv_count;
                if (vertex_colors != nullptr) {
                    color_sum0 += color_sums[neighbor * 3 + 0] * inv_count;
                    color_sum1 += color_sums[neighbor * 3 + 1] * inv_count;
                    color_sum2 += color_sums[neighbor * 3 + 2] * inv_count;
                }
                ++neighbors;
            }
        }
        if (neighbors == 0) {
            return;
        }

        const float inv_neighbors = ONE / static_cast<float>(neighbors);
        z                         = z_sum * inv_neighbors;
        if (vertex_colors != nullptr) {
            color0 = color_sum0 * inv_neighbors;
            color1 = color_sum1 * inv_neighbors;
            color2 = color_sum2 * inv_neighbors;
        }
    }

    const int64_t vertex_idx     = first_filled_vertex + idx;
    vertices[vertex_idx * 3 + 0] = cell_size * (static_cast<float>(cx) + HALF) + min_x;
    vertices[vertex_idx * 3 + 1] = cell_size * (static_cast<float>(cy) + HALF) + min_y;
    vertices[vertex_idx * 3 + 2] = z;
    cell_to_vertex[cell]         = static_cast<int>(vertex_idx);

    if (vertex_colors != nullptr) {
        vertex_colors[vertex_idx * 3 + 0] = static_cast<uint8_t>(color0);
        vertex_colors[vertex_idx * 3 + 1] = static_cast<uint8_t>(color1);
        vertex_colors[vertex_idx * 3 + 2] = static_cast<uint8_t>(color2);
    }
}

// Marking the referenced vertices here rather than in a separate pass is safe because every index
// handed to this helper is a present vertex, and concurrent byte writes of the same value need no
// atomics.
__device__ inline void write_triangle(int* triangles, uint8_t* referenced, int tri_idx, int a, int b, int c) {
    triangles[tri_idx * 3 + 0] = a;
    triangles[tri_idx * 3 + 1] = b;
    triangles[tri_idx * 3 + 2] = c;
    referenced[a]              = 1;
    referenced[b]              = 1;
    referenced[c]              = 1;
}

__global__ void build_triangles_kernel(
    const int* __restrict__ cell_to_vertex,
    int* __restrict__ triangles,
    int* __restrict__ triangle_count,
    uint8_t* __restrict__ referenced,
    int64_t n_2x2_blocks,
    int width,
    int height) {
    const int64_t block_2x2_idx = threadIdx.x + static_cast<int64_t>(blockIdx.x) * blockDim.x;
    if (block_2x2_idx >= n_2x2_blocks || width < 2 || height < 2) {
        return;
    }

    const int blocks_2x2_per_row = width - 1;
    const int cx                 = static_cast<int>(block_2x2_idx % blocks_2x2_per_row);
    const int cy                 = static_cast<int>(block_2x2_idx / blocks_2x2_per_row);
    if (cy >= height - 1) {
        return;
    }

    const int base = cy * width + cx;
    const int v00  = cell_to_vertex[base];
    const int v10  = cell_to_vertex[base + 1];
    const int v01  = cell_to_vertex[base + width];
    const int v11  = cell_to_vertex[base + width + 1];

    const bool p00    = v00 >= 0;
    const bool p10    = v10 >= 0;
    const bool p01    = v01 >= 0;
    const bool p11    = v11 >= 0;
    const int present = static_cast<int>(p00) + static_cast<int>(p10) + static_cast<int>(p01) + static_cast<int>(p11);

    if (present == 4) {
        const int out = atomicAdd(triangle_count, 2);
        write_triangle(triangles, referenced, out, v00, v10, v11);
        write_triangle(triangles, referenced, out + 1, v00, v11, v01);
    } else if (present == 3) {
        const int out = atomicAdd(triangle_count, 1);
        if (!p00) {
            write_triangle(triangles, referenced, out, v10, v11, v01);
        } else if (!p10) {
            write_triangle(triangles, referenced, out, v00, v11, v01);
        } else if (!p01) {
            write_triangle(triangles, referenced, out, v00, v10, v11);
        } else {
            write_triangle(triangles, referenced, out, v00, v10, v01);
        }
    }
}

__global__ void build_old_to_new_kernel(
    const int64_t* __restrict__ referenced_ids,
    int* __restrict__ old_to_new,
    int64_t n_referenced) {
    const int64_t idx = threadIdx.x + static_cast<int64_t>(blockIdx.x) * blockDim.x;
    if (idx >= n_referenced) {
        return;
    }
    old_to_new[referenced_ids[idx]] = static_cast<int>(idx);
}

__global__ void remap_triangles_kernel(
    const int* __restrict__ old_to_new,
    int* __restrict__ triangles,
    int64_t n_indices) {
    const int64_t idx = threadIdx.x + static_cast<int64_t>(blockIdx.x) * blockDim.x;
    if (idx >= n_indices) {
        return;
    }
    triangles[idx] = old_to_new[triangles[idx]];
}

// Flat blocks stop at 4 cells so fixed-scale road Gaussians on the kept vertices still overlap.
inline constexpr int MAX_FLAT_BLOCK          = 4;
inline constexpr int MAX_FAN_RING            = 4 * MAX_FLAT_BLOCK;
inline constexpr double FLAT_BLOCK_TOLERANCE = 0.1;
inline constexpr double BARYCENTRIC_EPSILON  = 1.0e-9;

struct LatticeBlock {
    const int* ids;
    const float* vertices;
    int width;
    int ox;
    int oy;
    int size;

    __device__ int id(int u, int v) const {
        return ids[(oy + v) * width + ox + u];
    }
    __device__ double height(int u, int v) const {
        return vertices[id(u, v) * 3 + 2];
    }
};

// Counter-clockwise walk around the block boundary, starting at its origin corner.
__device__ __forceinline__ void ring_position(int k, int size, int& u, int& v) {
    const int s = k % size;
    switch (k / size) {
    case 0: u = s, v = 0; break;
    case 1: u = size, v = s; break;
    case 2: u = size - s, v = size; break;
    default: u = 0, v = size - s; break;
    }
}

// Height of the dense grid triangulation, which splits every quad along its (0, 0)-(1, 1) diagonal.
__device__ double grid_surface_height(const LatticeBlock& block, double x, double y) {
    const int qx     = min(max(static_cast<int>(floor(x)), 0), block.size - 1);
    const int qy     = min(max(static_cast<int>(floor(y)), 0), block.size - 1);
    const double fx  = x - qx;
    const double fy  = y - qy;
    const double z00 = block.height(qx, qy);
    const double z11 = block.height(qx + 1, qy + 1);
    return fx >= fy ? z00 + fx * (block.height(qx + 1, qy) - z00) + fy * (z11 - block.height(qx + 1, qy))
                    : z00 + fy * (block.height(qx, qy + 1) - z00) + fx * (z11 - block.height(qx, qy + 1));
}

// Max |dense surface - center fan| over the block. Both surfaces are piecewise linear, so the max is
// attained at a vertex of their overlay: a lattice point or a spoke crossing a dense-grid edge.
// A null ``keep`` evaluates the fan over the four corners only.
__device__ double fan_max_error(const LatticeBlock& block, const uint8_t* keep) {
    const int size  = block.size;
    const int half  = size / 2;
    const double zc = block.height(half, half);
    int fan_u[MAX_FAN_RING];
    int fan_v[MAX_FAN_RING];
    double fan_z[MAX_FAN_RING];
    int n_fan = 0;
    for (int k = 0; k < 4 * size; ++k) {
        int u, v;
        ring_position(k, size, u, v);
        if (k % size == 0 || (keep != nullptr && keep[block.id(u, v)] != 0)) {
            fan_u[n_fan] = u;
            fan_v[n_fan] = v;
            fan_z[n_fan] = block.height(u, v);
            ++n_fan;
        }
    }

    double max_error = 0.0;
    auto spoke_error = [&](int i, double t) {
        const double x = half + t * (fan_u[i] - half);
        const double y = half + t * (fan_v[i] - half);
        max_error      = fmax(max_error, fabs(grid_surface_height(block, x, y) - (zc + t * (fan_z[i] - zc))));
    };
    for (int i = 0; i < n_fan; ++i) {
        const int dx = fan_u[i] - half;
        const int dy = fan_v[i] - half;
        const int dd = fan_u[i] - fan_v[i];
        for (int k = min(0, dx) + 1; k < max(0, dx); ++k)
            spoke_error(i, static_cast<double>(k) / dx);
        for (int k = min(0, dy) + 1; k < max(0, dy); ++k)
            spoke_error(i, static_cast<double>(k) / dy);
        for (int k = min(0, dd) + 1; k < max(0, dd); ++k)
            spoke_error(i, static_cast<double>(k) / dd);
    }

    for (int v = 0; v <= size; ++v) {
        for (int u = 0; u <= size; ++u) {
            const double px = u - half;
            const double py = v - half;
            for (int i = 0; i < n_fan; ++i) {
                const int j     = (i + 1) % n_fan;
                const double ax = fan_u[i] - half, ay = fan_v[i] - half;
                const double bx = fan_u[j] - half, by = fan_v[j] - half;
                const double det = ax * by - ay * bx;
                const double wa  = (px * by - py * bx) / det;
                const double wb  = (ax * py - ay * px) / det;
                if (wa >= -BARYCENTRIC_EPSILON && wb >= -BARYCENTRIC_EPSILON && wa + wb <= 1.0 + BARYCENTRIC_EPSILON) {
                    const double fan = zc + wa * (fan_z[i] - zc) + wb * (fan_z[j] - zc);
                    max_error        = fmax(max_error, fabs(block.height(u, v) - fan));
                    break;
                }
            }
        }
    }
    return max_error;
}

__global__ void scatter_lattice_kernel(
    const float* __restrict__ vertices,
    int* __restrict__ lattice,
    int* __restrict__ lattice_ids,
    int64_t n_vertices,
    int width,
    float min_x,
    float min_y,
    float inv_cell_size) {
    const int64_t idx = threadIdx.x + static_cast<int64_t>(blockIdx.x) * blockDim.x;
    if (idx >= n_vertices) {
        return;
    }
    const int lx                 = static_cast<int>(lrintf((vertices[idx * 3 + 0] - min_x) * inv_cell_size));
    const int ly                 = static_cast<int>(lrintf((vertices[idx * 3 + 1] - min_y) * inv_cell_size));
    lattice[idx * 2 + 0]         = lx;
    lattice[idx * 2 + 1]         = ly;
    lattice_ids[ly * width + lx] = static_cast<int>(idx);
}

// Marks fully occupied blocks whose corner fan stays within tolerance, skipping cells a coarser
// merged block already covers.
__global__ void mark_flat_blocks_kernel(
    const int* __restrict__ lattice_ids,
    const float* __restrict__ vertices,
    const uint8_t* __restrict__ coarse_merged,
    uint8_t* __restrict__ merged,
    int blocks_x,
    int n_blocks,
    int coarse_blocks_x,
    int width,
    int size,
    double tolerance) {
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= n_blocks) {
        return;
    }
    const LatticeBlock block{lattice_ids, vertices, width, (idx % blocks_x) * size, (idx / blocks_x) * size, size};
    if (coarse_merged != nullptr &&
        coarse_merged[(block.oy / (2 * size)) * coarse_blocks_x + block.ox / (2 * size)] != 0) {
        return;
    }
    for (int v = 0; v <= size; ++v) {
        for (int u = 0; u <= size; ++u) {
            if (block.id(u, v) < 0) {
                return;
            }
        }
    }
    merged[idx] = fan_max_error(block, nullptr) <= tolerance ? 1 : 0;
}

// Reconsiders fine blocks that were skipped because their coarse parent was merged, but that parent
// subsequently split when it was verified against its final ring vertices.
__global__ void mark_split_subblocks_kernel(
    const int* __restrict__ lattice_ids,
    const float* __restrict__ vertices,
    const uint8_t* __restrict__ coarse_split,
    uint8_t* __restrict__ merged,
    int blocks_x,
    int n_blocks,
    int coarse_blocks_x,
    int width,
    int size,
    double tolerance) {
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= n_blocks) {
        return;
    }
    const LatticeBlock block{lattice_ids, vertices, width, (idx % blocks_x) * size, (idx / blocks_x) * size, size};
    if (coarse_split[(block.oy / (2 * size)) * coarse_blocks_x + block.ox / (2 * size)] == 0) {
        return;
    }
    // A split coarse block was fully occupied, so each of its sub-blocks is also fully occupied.
    merged[idx] = fan_max_error(block, nullptr) <= tolerance ? 1 : 0;
}

__global__ void mark_kept_triangles_kernel(
    const int* __restrict__ triangles,
    const int* __restrict__ lattice,
    const uint8_t* __restrict__ merged4,
    const uint8_t* __restrict__ merged2,
    uint8_t* __restrict__ triangle_kept,
    uint8_t* __restrict__ keep,
    int64_t n_triangles,
    int blocks4_x,
    int blocks2_x) {
    const int64_t idx = threadIdx.x + static_cast<int64_t>(blockIdx.x) * blockDim.x;
    if (idx >= n_triangles) {
        return;
    }
    const int a        = triangles[idx * 3 + 0];
    const int b        = triangles[idx * 3 + 1];
    const int c        = triangles[idx * 3 + 2];
    const int qx       = min(lattice[a * 2], min(lattice[b * 2], lattice[c * 2]));
    const int qy       = min(lattice[a * 2 + 1], min(lattice[b * 2 + 1], lattice[c * 2 + 1]));
    const bool kept    = merged4[(qy / 4) * blocks4_x + qx / 4] == 0 && merged2[(qy / 2) * blocks2_x + qx / 2] == 0;
    triangle_kept[idx] = kept ? 1 : 0;
    if (kept) {
        keep[a] = 1;
        keep[b] = 1;
        keep[c] = 1;
    }
}

__global__ void mark_block_anchors_kernel(
    const int* __restrict__ lattice_ids,
    const uint8_t* __restrict__ merged,
    uint8_t* __restrict__ keep,
    int blocks_x,
    int n_blocks,
    int width,
    int size) {
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= n_blocks || merged[idx] == 0) {
        return;
    }
    const LatticeBlock block{lattice_ids, nullptr, width, (idx % blocks_x) * size, (idx / blocks_x) * size, size};
    keep[block.id(0, 0)]               = 1;
    keep[block.id(size, 0)]            = 1;
    keep[block.id(0, size)]            = 1;
    keep[block.id(size, size)]         = 1;
    keep[block.id(size / 2, size / 2)] = 1;
}

// Splits merged blocks whose fan over the currently kept ring vertices leaves tolerance.
__global__ void verify_flat_blocks_kernel(
    const int* __restrict__ lattice_ids,
    const float* __restrict__ vertices,
    const uint8_t* __restrict__ keep,
    uint8_t* __restrict__ merged,
    uint8_t* __restrict__ split,
    int* __restrict__ n_split,
    int blocks_x,
    int n_blocks,
    int width,
    int size,
    double tolerance) {
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= n_blocks || merged[idx] == 0) {
        return;
    }
    const LatticeBlock block{lattice_ids, vertices, width, (idx % blocks_x) * size, (idx / blocks_x) * size, size};
    if (fan_max_error(block, keep) > tolerance) {
        merged[idx] = 0;
        if (split != nullptr) {
            split[idx] = 1;
        }
        atomicAdd(n_split, 1);
    }
}

// Writes each merged block's fan into its own fixed slots; unused slots stay -1.
__global__ void emit_block_fans_kernel(
    const int* __restrict__ lattice_ids,
    const int64_t* __restrict__ merged_ids,
    const uint8_t* __restrict__ keep,
    const int* __restrict__ old_to_new,
    int* __restrict__ fans,
    int blocks_x,
    int64_t n_merged,
    int width,
    int size) {
    const int64_t idx = threadIdx.x + static_cast<int64_t>(blockIdx.x) * blockDim.x;
    if (idx >= n_merged) {
        return;
    }
    const int block_idx = static_cast<int>(merged_ids[idx]);
    const LatticeBlock block{
        lattice_ids, nullptr, width, (block_idx % blocks_x) * size, (block_idx / blocks_x) * size, size};
    const int center = old_to_new[block.id(size / 2, size / 2)];
    int ring[MAX_FAN_RING];
    int n_fan = 0;
    for (int k = 0; k < 4 * size; ++k) {
        int u, v;
        ring_position(k, size, u, v);
        const int id = block.id(u, v);
        if (keep[id] != 0) {
            ring[n_fan++] = old_to_new[id];
        }
    }
    int* out = fans + static_cast<int64_t>(idx) * 4 * size * 3;
    for (int i = 0; i < n_fan; ++i) {
        out[i * 3 + 0] = center;
        out[i * 3 + 1] = ring[i];
        out[i * 3 + 2] = ring[(i + 1) % n_fan];
    }
}

// Rows up to this degree use transposed storage for adjacent vertex threads.
inline constexpr int SHORT_NEIGHBOR_CAPACITY = 8;
// Bound insertion sort's quadratic work independently of the storage layout.
inline constexpr int INSERTION_SORT_MAX_DEGREE = 32;
// Longer reductions accumulate in double to limit floating-point roundoff.
inline constexpr int FLOAT_SUM_MAX_DEGREE = 32;

struct SmoothingRowLayout {
    int64_t start;
    int64_t stride;

    __device__ __forceinline__ int64_t position(int64_t slot) const {
        return start + slot * stride;
    }
};

__device__ __forceinline__ SmoothingRowLayout smoothing_row_layout(
    int64_t vertex, int64_t begin, int64_t degree, int64_t n_vertices) {
    if (degree <= SHORT_NEIGHBOR_CAPACITY) {
        // Adjacent vertex threads access adjacent entries at the same neighbor slot.
        return {vertex, n_vertices};
    }
    // Long rows occupy contiguous spans after the transposed region.
    return {SHORT_NEIGHBOR_CAPACITY * n_vertices + begin, 1};
}

template <typename Index>
__device__ Index atomic_neighbor_count(Index* value, int delta) {
    if constexpr (sizeof(Index) == sizeof(int)) {
        return atomicAdd(value, delta);
    } else {
        // CUDA only exposes unsigned 64-bit atomicAdd; two's-complement addition
        // preserves the signed increment or decrement bit pattern used here.
        return static_cast<Index>(atomicAdd(reinterpret_cast<unsigned long long*>(value),
                                            static_cast<unsigned long long>(delta)));
    }
}

template <typename Index>
__global__ void count_smoothing_neighbors_kernel(
    const int64_t* __restrict__ edges,
    Index* __restrict__ counts,
    int64_t n_edges,
    int64_t n_vertices) {
    const int64_t idx = threadIdx.x + static_cast<int64_t>(blockIdx.x) * blockDim.x;
    if (idx >= n_edges) {
        return;
    }

    const int64_t i = edges[idx * 2 + 0];
    const int64_t j = edges[idx * 2 + 1];
    if (i < 0 || i >= n_vertices || j < 0 || j >= n_vertices) {
        return;
    }
    // Shift degrees by one element so the inclusive scan yields each row's start.
    atomic_neighbor_count(counts + i + 1, 1);
    atomic_neighbor_count(counts + j + 1, 1);
}

template <typename Index>
__device__ __forceinline__ void insert_smoothing_neighbor(
    int64_t vertex, int64_t neighbor, const Index* offsets,
    Index* counts, Index* neighbors, int64_t n_vertices) {
    // Atomic countdowns assign each incident edge a unique slot within its row.
    const Index remaining                       = atomic_neighbor_count(counts + vertex + 1, -1);
    const Index degree                          = offsets[vertex + 1] - offsets[vertex];
    const auto row                              = smoothing_row_layout(vertex, offsets[vertex], degree, n_vertices);
    neighbors[row.position(degree - remaining)] = static_cast<Index>(neighbor);
}

template <typename Index>
__global__ void fill_smoothing_neighbors_kernel(
    const int64_t* __restrict__ edges,
    const Index* __restrict__ offsets,
    Index* __restrict__ counts,
    Index* __restrict__ neighbors,
    int64_t n_edges,
    int64_t n_vertices) {
    const int64_t idx = threadIdx.x + static_cast<int64_t>(blockIdx.x) * blockDim.x;
    if (idx >= n_edges) {
        return;
    }

    const int64_t i = edges[idx * 2 + 0];
    const int64_t j = edges[idx * 2 + 1];
    if (i < 0 || i >= n_vertices || j < 0 || j >= n_vertices) {
        return;
    }
    // Each undirected edge contributes twice, including self-edges.
    insert_smoothing_neighbor(i, j, offsets, counts, neighbors, n_vertices);
    insert_smoothing_neighbor(j, i, offsets, counts, neighbors, n_vertices);
}

template <typename Index>
__device__ void sift_neighbor_heap(Index* row, Index root, Index size) {
    while (root < size / 2) {
        Index child = root * 2 + 1;
        if (child + 1 < size && row[child] < row[child + 1]) {
            ++child;
        }
        if (row[root] >= row[child]) {
            break;
        }
        const Index value = row[root];
        row[root]         = row[child];
        row[child]        = value;
        root              = child;
    }
}

template <typename Index>
__device__ __forceinline__ void sort_smoothing_neighbors(Index* row, Index size) {
    if (size <= INSERTION_SORT_MAX_DEGREE) {
        // Insertion sort avoids heap bookkeeping for small neighborhoods.
        for (Index k = 1; k < size; ++k) {
            const Index value = row[k];
            Index position    = k;
            while (position > 0 && row[position - 1] > value) {
                row[position] = row[position - 1];
                --position;
            }
            row[position] = value;
        }
    } else {
        // Heap sort bounds high-degree row work to O(degree log degree).
        for (Index k = size / 2; k > 0; --k) {
            sift_neighbor_heap<Index>(row, k - 1, size);
        }
        for (Index end = size - 1; end > 0; --end) {
            const Index value = row[0];
            row[0]            = row[end];
            row[end]          = value;
            sift_neighbor_heap<Index>(row, 0, end);
        }
    }
}

template <typename Index>
__global__ void prepare_smoothing_rows_kernel(
    const float* __restrict__ vertices,
    const Index* __restrict__ offsets,
    Index* __restrict__ neighbors,
    float* __restrict__ weights,
    float* __restrict__ weight_sums,
    float* __restrict__ heights,
    float* __restrict__ out,
    int64_t n_vertices,
    int axis) {
    const int64_t idx = threadIdx.x + static_cast<int64_t>(blockIdx.x) * blockDim.x;
    if (idx >= n_vertices) {
        return;
    }
    const Index begin = offsets[idx];
    const Index size  = offsets[idx + 1] - begin;
    const auto layout = smoothing_row_layout(idx, begin, size, n_vertices);
    Index* row        = neighbors + layout.start;
    Index short_row[SHORT_NEIGHBOR_CAPACITY];
    if (size <= SHORT_NEIGHBOR_CAPACITY) {
        // Copy the transposed row into a contiguous per-thread array for sorting.
        for (Index k = 0; k < size; ++k) {
            short_row[k] = neighbors[layout.position(k)];
        }
        row = short_row;
    }
    // Sorting by neighbor index fixes the floating-point reduction order.
    sort_smoothing_neighbors(row, size);

    // Compute weights once from the input geometry, in sorted neighbor order.
    float sum          = 0.0f;
    double precise_sum = 0.0;
    for (Index k = 0; k < size; ++k) {
        const Index neighbor   = row[k];
        const int64_t position = layout.position(k);
        if (size <= SHORT_NEIGHBOR_CAPACITY) {
            neighbors[position] = neighbor;
        }
        const float dx     = vertices[idx * 3] - vertices[neighbor * 3];
        const float dy     = vertices[idx * 3 + 1] - vertices[neighbor * 3 + 1];
        const float dz     = vertices[idx * 3 + 2] - vertices[neighbor * 3 + 2];
        const float weight = ONE / fmaxf(sqrtf(dx * dx + dy * dy + dz * dz), NORM_EPSILON);
        weights[position]  = weight;
        if (size > FLOAT_SUM_MAX_DEGREE) {
            // Double accumulation limits roundoff in long rows before float storage.
            precise_sum += weight;
        } else {
            sum += weight;
        }
    }
    weight_sums[idx] = size > FLOAT_SUM_MAX_DEGREE ? static_cast<float>(precise_sum) : sum;
    heights[idx]     = vertices[idx * 3 + axis];
    for (int coordinate = 0; coordinate < 3; ++coordinate) {
        out[idx * 3 + coordinate] = vertices[idx * 3 + coordinate];
    }
}

template <typename Accumulator, typename Index>
__device__ __forceinline__ float weighted_neighbor_sum(
    SmoothingRowLayout layout, Index degree, const Index* neighbors,
    const float* weights, const float* heights) {
    Accumulator sum = 0;
    // Serial traversal preserves the sorted neighbor reduction order.
    for (Index k = 0; k < degree; ++k) {
        const int64_t position = layout.position(k);
        // Multiply in float before widening, preserving the product's rounding.
        sum += static_cast<Accumulator>(weights[position] * heights[neighbors[position]]);
    }
    return static_cast<float>(sum);
}

template <typename Index>
__global__ void smooth_neighbor_rows_kernel(
    const Index* __restrict__ offsets,
    const Index* __restrict__ neighbors,
    const float* __restrict__ weights,
    const float* __restrict__ weight_sums,
    const float* __restrict__ heights,
    float* __restrict__ next_heights,
    int64_t n_vertices,
    float smoothness,
    int output_stride) {
    const int64_t idx = threadIdx.x + static_cast<int64_t>(blockIdx.x) * blockDim.x;
    if (idx >= n_vertices) {
        return;
    }

    float value = heights[idx];
    if (weight_sums[idx] > 0.0f) {
        const Index begin  = offsets[idx];
        const Index end    = offsets[idx + 1];
        const Index degree = end - begin;
        const auto layout  = smoothing_row_layout(idx, begin, degree, n_vertices);
        const float sum    = degree > FLOAT_SUM_MAX_DEGREE
                                 ? weighted_neighbor_sum<double>(layout, degree, neighbors, weights, heights)
                                 : weighted_neighbor_sum<float>(layout, degree, neighbors, weights, heights);
        value              = (sum / weight_sums[idx]) * smoothness + value * (ONE - smoothness);
    }
    next_heights[idx * output_stride] = value;
}

__global__ void accumulate_face_normals_kernel(
    const float* __restrict__ vertices,
    const int* __restrict__ triangles,
    float* __restrict__ vertex_normals,
    int64_t n_triangles,
    int64_t n_vertices) {
    const int64_t idx = threadIdx.x + static_cast<int64_t>(blockIdx.x) * blockDim.x;
    if (idx >= n_triangles) {
        return;
    }

    const int i0 = triangles[idx * 3 + 0];
    const int i1 = triangles[idx * 3 + 1];
    const int i2 = triangles[idx * 3 + 2];
    if (i0 < 0 || i0 >= n_vertices || i1 < 0 || i1 >= n_vertices || i2 < 0 || i2 >= n_vertices) {
        return;
    }
    const float ax   = vertices[i1 * 3 + 0] - vertices[i0 * 3 + 0];
    const float ay   = vertices[i1 * 3 + 1] - vertices[i0 * 3 + 1];
    const float az   = vertices[i1 * 3 + 2] - vertices[i0 * 3 + 2];
    const float bx   = vertices[i2 * 3 + 0] - vertices[i0 * 3 + 0];
    const float by   = vertices[i2 * 3 + 1] - vertices[i0 * 3 + 1];
    const float bz   = vertices[i2 * 3 + 2] - vertices[i0 * 3 + 2];
    float nx         = ay * bz - az * by;
    float ny         = az * bx - ax * bz;
    float nz         = ax * by - ay * bx;
    const float norm = fmaxf(sqrtf(nx * nx + ny * ny + nz * nz), NORM_EPSILON);
    nx /= norm;
    ny /= norm;
    nz /= norm;

    atomicAdd(&vertex_normals[i0 * 3 + 0], nx);
    atomicAdd(&vertex_normals[i0 * 3 + 1], ny);
    atomicAdd(&vertex_normals[i0 * 3 + 2], nz);
    atomicAdd(&vertex_normals[i1 * 3 + 0], nx);
    atomicAdd(&vertex_normals[i1 * 3 + 1], ny);
    atomicAdd(&vertex_normals[i1 * 3 + 2], nz);
    atomicAdd(&vertex_normals[i2 * 3 + 0], nx);
    atomicAdd(&vertex_normals[i2 * 3 + 1], ny);
    atomicAdd(&vertex_normals[i2 * 3 + 2], nz);
}

__global__ void normalize_normals_kernel(float* __restrict__ normals, int64_t n_vertices) {
    const int64_t idx = threadIdx.x + static_cast<int64_t>(blockIdx.x) * blockDim.x;
    if (idx >= n_vertices) {
        return;
    }
    float nx             = normals[idx * 3 + 0];
    float ny             = normals[idx * 3 + 1];
    float nz             = normals[idx * 3 + 2];
    const float norm     = fmaxf(sqrtf(nx * nx + ny * ny + nz * nz), NORM_EPSILON);
    normals[idx * 3 + 0] = nx / norm;
    normals[idx * 3 + 1] = ny / norm;
    normals[idx * 3 + 2] = nz / norm;
}

__global__ void ground_compatible_kernel(
    const float* __restrict__ points,
    const float* __restrict__ normals,
    const float* __restrict__ ground_control_point,
    const float* __restrict__ ref_normal,
    bool* __restrict__ out,
    int64_t n_points,
    float max_distance,
    float min_cos_angle) {
    const int64_t first_idx = threadIdx.x + static_cast<int64_t>(blockIdx.x) * blockDim.x;
    const int64_t stride    = static_cast<int64_t>(blockDim.x) * gridDim.x;

    for (int64_t idx = first_idx; idx < n_points; idx += stride) {
        const float nx = normals[idx * 3 + 0];
        const float ny = normals[idx * 3 + 1];
        const float nz = normals[idx * 3 + 2];
        const float px = points[idx * 3 + 0];
        const float py = points[idx * 3 + 1];
        const float pz = points[idx * 3 + 2];

        const float plane_offset = -(nx * px + ny * py + nz * pz);
        const float distance     = fabsf(
            nx * ground_control_point[0] + ny * ground_control_point[1] + nz * ground_control_point[2] + plane_offset);
        const float cos_angle = nx * ref_normal[0] + ny * ref_normal[1] + nz * ref_normal[2];
        out[idx]              = distance <= max_distance && cos_angle > min_cos_angle;
    }
}

__device__ __forceinline__ float clamp_unit(const float value) {
    return fminf(fmaxf(value, -ONE), ONE);
}

__device__ __forceinline__ float hann_weight(const float value, const float threshold) {
    const float x = clamp_unit(value / threshold);
    return HALF + HALF * cosf(PI * x);
}

__global__ void build_plane_hypotheses_kernel(
    const float* __restrict__ points,
    const float* __restrict__ normals,
    const int64_t* __restrict__ hypothesis_indices,
    float* __restrict__ plane_normals,
    float* __restrict__ plane_offsets,
    float* __restrict__ normal_lengths,
    int64_t n_hypotheses,
    int64_t n_points) {
    const int64_t idx = threadIdx.x + static_cast<int64_t>(blockIdx.x) * blockDim.x;
    if (idx >= n_hypotheses) {
        return;
    }

    const int64_t point_idx = hypothesis_indices[idx];
    if (point_idx < 0 || point_idx >= n_points) {
        plane_normals[idx * 3 + 0] = 0.0f;
        plane_normals[idx * 3 + 1] = 0.0f;
        plane_normals[idx * 3 + 2] = 0.0f;
        plane_offsets[idx]         = 0.0f;
        normal_lengths[idx]        = NORM_EPSILON;
        return;
    }
    const float nx             = normals[point_idx * 3 + 0];
    const float ny             = normals[point_idx * 3 + 1];
    const float nz             = normals[point_idx * 3 + 2];
    const float px             = points[point_idx * 3 + 0];
    const float py             = points[point_idx * 3 + 1];
    const float pz             = points[point_idx * 3 + 2];
    plane_normals[idx * 3 + 0] = nx;
    plane_normals[idx * 3 + 1] = ny;
    plane_normals[idx * 3 + 2] = nz;
    plane_offsets[idx]         = -(nx * px + ny * py + nz * pz);
    normal_lengths[idx]        = fmaxf(sqrtf(nx * nx + ny * ny + nz * nz), NORM_EPSILON);
}

__global__ void score_plane_hypotheses_kernel(
    const float* __restrict__ points,
    const float* __restrict__ normals,
    const int64_t* __restrict__ eval_indices,
    const float* __restrict__ plane_normals,
    const float* __restrict__ plane_offsets,
    const float* __restrict__ normal_lengths,
    float* __restrict__ scores,
    int64_t n_eval_points,
    int64_t n_points,
    float distance_threshold,
    float angle_threshold_deg) {
    const int64_t hypothesis_idx  = blockIdx.x;
    const float nx                = plane_normals[hypothesis_idx * 3 + 0];
    const float ny                = plane_normals[hypothesis_idx * 3 + 1];
    const float nz                = plane_normals[hypothesis_idx * 3 + 2];
    const float offset            = plane_offsets[hypothesis_idx];
    const float normal_length     = normal_lengths[hypothesis_idx];
    const float inv_normal_length = ONE / normal_length;

    float partial_score = 0.0f;
    for (int64_t eval_idx = threadIdx.x; eval_idx < n_eval_points; eval_idx += blockDim.x) {
        const int64_t point_idx = eval_indices[eval_idx];
        if (point_idx < 0 || point_idx >= n_points) {
            continue;
        }
        const float px        = points[point_idx * 3 + 0];
        const float py        = points[point_idx * 3 + 1];
        const float pz        = points[point_idx * 3 + 2];
        const float pnx       = normals[point_idx * 3 + 0];
        const float pny       = normals[point_idx * 3 + 1];
        const float pnz       = normals[point_idx * 3 + 2];
        const float distance  = fabsf(nx * px + ny * py + nz * pz + offset) * inv_normal_length;
        const float dot       = clamp_unit((pnx * nx + pny * ny + pnz * nz) * inv_normal_length);
        const float angle_deg = acosf(dot) * RAD_TO_DEG;
        partial_score += hann_weight(distance, distance_threshold) * hann_weight(angle_deg, angle_threshold_deg);
    }

    __shared__ typename BlockReduce::TempStorage temp_storage;
    const float block_score = BlockReduce(temp_storage).Sum(partial_score);
    if (threadIdx.x == 0) {
        scores[hypothesis_idx] = block_score;
    }
}

__global__ void select_best_plane_kernel(
    const float* __restrict__ plane_normals,
    const float* __restrict__ plane_offsets,
    const float* __restrict__ scores,
    float* __restrict__ best_normal,
    float* __restrict__ best_offset,
    int64_t n_hypotheses) {
    if (blockIdx.x != 0 || threadIdx.x != 0) {
        return;
    }

    int64_t best_idx = 0;
    float best_score = scores[0];
    for (int64_t idx = 1; idx < n_hypotheses; ++idx) {
        const float score = scores[idx];
        if (score > best_score) {
            best_score = score;
            best_idx   = idx;
        }
    }
    best_normal[0] = plane_normals[best_idx * 3 + 0];
    best_normal[1] = plane_normals[best_idx * 3 + 1];
    best_normal[2] = plane_normals[best_idx * 3 + 2];
    best_offset[0] = plane_offsets[best_idx];
}

__global__ void mark_plane_inliers_kernel(
    const float* __restrict__ points,
    const float* __restrict__ normals,
    const float* __restrict__ best_normal,
    const float* __restrict__ best_offset,
    bool* __restrict__ inlier_mask,
    int64_t n_points,
    float distance_threshold,
    float angle_threshold_deg) {
    const int64_t idx = threadIdx.x + static_cast<int64_t>(blockIdx.x) * blockDim.x;
    if (idx >= n_points) {
        return;
    }

    const float nx                = best_normal[0];
    const float ny                = best_normal[1];
    const float nz                = best_normal[2];
    const float inv_normal_length = ONE / fmaxf(sqrtf(nx * nx + ny * ny + nz * nz), NORM_EPSILON);
    const float px                = points[idx * 3 + 0];
    const float py                = points[idx * 3 + 1];
    const float pz                = points[idx * 3 + 2];
    const float pnx               = normals[idx * 3 + 0];
    const float pny               = normals[idx * 3 + 1];
    const float pnz               = normals[idx * 3 + 2];
    const float distance          = fabsf(nx * px + ny * py + nz * pz + best_offset[0]) * inv_normal_length;
    const float dot               = clamp_unit((pnx * nx + pny * ny + pnz * nz) * inv_normal_length);
    const float angle_deg         = acosf(dot) * RAD_TO_DEG;
    inlier_mask[idx]              = distance <= distance_threshold && angle_deg <= angle_threshold_deg;
}

__device__ __forceinline__ int64_t find_pack_for_index(
    const int64_t* __restrict__ pack_info,
    const int64_t n_packs,
    const int start_column,
    const int count_column,
    const int64_t index) {
    for (int64_t pack_idx = 0; pack_idx < n_packs; ++pack_idx) {
        const int64_t start = pack_info[pack_idx * PACK_INFO_COLUMNS + start_column];
        const int64_t count = pack_info[pack_idx * PACK_INFO_COLUMNS + count_column];
        if (index >= start && index < start + count) {
            return pack_idx;
        }
    }
    return -1;
}

__global__ void score_plane_hypotheses_batched_kernel(
    const float* __restrict__ points,
    const float* __restrict__ normals,
    const int64_t* __restrict__ eval_indices,
    const int64_t* __restrict__ pack_info,
    const float* __restrict__ plane_normals,
    const float* __restrict__ plane_offsets,
    const float* __restrict__ normal_lengths,
    float* __restrict__ scores,
    int64_t n_packs,
    int64_t n_points,
    float distance_threshold,
    float angle_threshold_deg) {
    const int64_t hypothesis_idx = blockIdx.x;
    const int64_t pack_idx       = find_pack_for_index(
        pack_info, n_packs, HYPOTHESIS_START_COLUMN, HYPOTHESIS_COUNT_COLUMN, hypothesis_idx);
    if (pack_idx < 0) {
        return;
    }

    const int64_t eval_start      = pack_info[pack_idx * PACK_INFO_COLUMNS + EVAL_START_COLUMN];
    const int64_t eval_count      = pack_info[pack_idx * PACK_INFO_COLUMNS + EVAL_COUNT_COLUMN];
    const float nx                = plane_normals[hypothesis_idx * 3 + 0];
    const float ny                = plane_normals[hypothesis_idx * 3 + 1];
    const float nz                = plane_normals[hypothesis_idx * 3 + 2];
    const float offset            = plane_offsets[hypothesis_idx];
    const float inv_normal_length = ONE / normal_lengths[hypothesis_idx];

    float partial_score = 0.0f;
    for (int64_t local_eval_idx = threadIdx.x; local_eval_idx < eval_count; local_eval_idx += blockDim.x) {
        const int64_t point_idx = eval_indices[eval_start + local_eval_idx];
        if (point_idx < 0 || point_idx >= n_points) {
            continue;
        }
        const float px        = points[point_idx * 3 + 0];
        const float py        = points[point_idx * 3 + 1];
        const float pz        = points[point_idx * 3 + 2];
        const float pnx       = normals[point_idx * 3 + 0];
        const float pny       = normals[point_idx * 3 + 1];
        const float pnz       = normals[point_idx * 3 + 2];
        const float distance  = fabsf(nx * px + ny * py + nz * pz + offset) * inv_normal_length;
        const float dot       = clamp_unit((pnx * nx + pny * ny + pnz * nz) * inv_normal_length);
        const float angle_deg = acosf(dot) * RAD_TO_DEG;
        partial_score += hann_weight(distance, distance_threshold) * hann_weight(angle_deg, angle_threshold_deg);
    }

    __shared__ typename BlockReduce::TempStorage temp_storage;
    const float block_score = BlockReduce(temp_storage).Sum(partial_score);
    if (threadIdx.x == 0) {
        scores[hypothesis_idx] = block_score;
    }
}

__global__ void select_best_planes_batched_kernel(
    const int64_t* __restrict__ pack_info,
    const float* __restrict__ plane_normals,
    const float* __restrict__ plane_offsets,
    const float* __restrict__ scores,
    float* __restrict__ best_normals,
    float* __restrict__ best_offsets,
    int64_t n_packs) {
    const int64_t pack_idx = blockIdx.x;
    if (pack_idx >= n_packs || threadIdx.x != 0) {
        return;
    }

    const int64_t hypothesis_start = pack_info[pack_idx * PACK_INFO_COLUMNS + HYPOTHESIS_START_COLUMN];
    const int64_t hypothesis_count = pack_info[pack_idx * PACK_INFO_COLUMNS + HYPOTHESIS_COUNT_COLUMN];
    int64_t best_idx               = hypothesis_start;
    float best_score               = scores[best_idx];
    for (int64_t local_idx = 1; local_idx < hypothesis_count; ++local_idx) {
        const int64_t idx = hypothesis_start + local_idx;
        const float score = scores[idx];
        if (score > best_score) {
            best_score = score;
            best_idx   = idx;
        }
    }
    best_normals[pack_idx * 3 + 0] = plane_normals[best_idx * 3 + 0];
    best_normals[pack_idx * 3 + 1] = plane_normals[best_idx * 3 + 1];
    best_normals[pack_idx * 3 + 2] = plane_normals[best_idx * 3 + 2];
    best_offsets[pack_idx]         = plane_offsets[best_idx];
}

__global__ void mark_plane_inliers_batched_kernel(
    const float* __restrict__ points,
    const float* __restrict__ normals,
    const int64_t* __restrict__ pack_info,
    const float* __restrict__ best_normals,
    const float* __restrict__ best_offsets,
    bool* __restrict__ inlier_mask,
    int64_t n_points,
    int64_t n_packs,
    float distance_threshold,
    float angle_threshold_deg) {
    const int64_t idx = threadIdx.x + static_cast<int64_t>(blockIdx.x) * blockDim.x;
    if (idx >= n_points) {
        return;
    }
    const int64_t pack_idx =
        find_pack_for_index(pack_info, n_packs, POINT_START_COLUMN, POINT_COUNT_COLUMN, idx);
    if (pack_idx < 0) {
        inlier_mask[idx] = false;
        return;
    }

    const float nx                = best_normals[pack_idx * 3 + 0];
    const float ny                = best_normals[pack_idx * 3 + 1];
    const float nz                = best_normals[pack_idx * 3 + 2];
    const float inv_normal_length = ONE / fmaxf(sqrtf(nx * nx + ny * ny + nz * nz), NORM_EPSILON);
    const float px                = points[idx * 3 + 0];
    const float py                = points[idx * 3 + 1];
    const float pz                = points[idx * 3 + 2];
    const float pnx               = normals[idx * 3 + 0];
    const float pny               = normals[idx * 3 + 1];
    const float pnz               = normals[idx * 3 + 2];
    const float distance          = fabsf(nx * px + ny * py + nz * pz + best_offsets[pack_idx]) * inv_normal_length;
    const float dot               = clamp_unit((pnx * nx + pny * ny + pnz * nz) * inv_normal_length);
    const float angle_deg         = acosf(dot) * RAD_TO_DEG;
    inlier_mask[idx]              = distance <= distance_threshold && angle_deg <= angle_threshold_deg;
}

} // namespace

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> build_grid_mesh_mean_cu(
    const torch::Tensor& points,
    const torch::Tensor& colors,
    const double cell_size,
    const int min_points_per_cell,
    const int hole_fill_min_neighbors) {
    CHECK_INPUT(points);
    at::cuda::CUDAGuard device_guard(points.device());
    TORCH_CHECK(points.scalar_type() == torch::kFloat32, "points must be float32");
    TORCH_CHECK(points.dim() == 2 && points.size(1) == 3, "points must have shape (N, 3)");
    TORCH_CHECK(cell_size > 0.0, "cell_size must be positive");
    TORCH_CHECK(min_points_per_cell >= 1, "min_points_per_cell must be >= 1");
    TORCH_CHECK(
        hole_fill_min_neighbors >= 0 && hole_fill_min_neighbors <= 8,
        "hole_fill_min_neighbors must be in [0, 8]");

    const bool has_colors = colors.defined();
    if (has_colors) {
        CHECK_INPUT(colors);
        check_same_device(points, colors, "colors");
        TORCH_CHECK(colors.scalar_type() == torch::kUInt8, "colors must be uint8");
        TORCH_CHECK(colors.sizes() == points.sizes(), "colors must have shape (N, 3)");
    }

    const int64_t n_points = points.size(0);
    auto point_options     = points.options();
    auto int_options       = point_options.dtype(torch::kInt32);
    auto byte_options      = point_options.dtype(torch::kUInt8);
    if (n_points == 0) {
        return {
            torch::empty({0, 3}, point_options),
            torch::empty({0, 3}, int_options),
            has_colors ? torch::empty({0, 3}, byte_options) : torch::Tensor(),
        };
    }

    auto xy                   = points.slice(1, 0, 2);
    auto bbox_min_t           = std::get<0>(xy.min(0));
    auto bbox_max_t           = std::get<0>(xy.max(0));
    const float min_x         = bbox_min_t[0].item<float>();
    const float min_y         = bbox_min_t[1].item<float>();
    const float max_x         = bbox_max_t[0].item<float>() + static_cast<float>(cell_size * BBOX_PAD_SCALE);
    const float max_y         = bbox_max_t[1].item<float>() + static_cast<float>(cell_size * BBOX_PAD_SCALE);
    const int width           = std::max(1, static_cast<int>(std::ceil((max_x - min_x) / cell_size)));
    const int height          = std::max(1, static_cast<int>(std::ceil((max_y - min_y) / cell_size)));
    const int64_t total_cells = static_cast<int64_t>(width) * static_cast<int64_t>(height);
    TORCH_CHECK(total_cells <= std::numeric_limits<int>::max(), "BEV grid is too large for int32 indexing");

    auto z_sums = torch::zeros({total_cells}, point_options);
    auto counts = torch::zeros({total_cells}, int_options);
    torch::Tensor color_sums;
    if (has_colors) {
        color_sums = torch::zeros({total_cells, 3}, point_options);
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    accumulate_grid_kernel<<<blocks_for(n_points), THREADS_PER_BLOCK, 0, stream>>>(
        points.data_ptr<float>(),
        has_colors ? colors.data_ptr<uint8_t>() : nullptr,
        z_sums.data_ptr<float>(),
        has_colors ? color_sums.data_ptr<float>() : nullptr,
        counts.data_ptr<int>(),
        n_points,
        width,
        height,
        min_x,
        min_y,
        static_cast<float>(1.0 / cell_size));
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    auto occupied_ids        = torch::nonzero(counts >= min_points_per_cell).flatten().contiguous();
    const int64_t n_occupied = occupied_ids.size(0);
    auto fillable_ids        = torch::empty({0}, occupied_ids.options());
    auto fill_z_sums         = torch::zeros({total_cells}, point_options);
    auto fill_weight_sums    = torch::zeros({total_cells}, int_options);
    torch::Tensor fill_color_sums;
    if (has_colors) {
        fill_color_sums = torch::zeros({total_cells, 3}, point_options);
    }
    auto fillable_mask = torch::zeros({total_cells}, byte_options);
    const int words_x  = (width + 31) / 32;
    const int words_y  = (height + 31) / 32;
    auto row_bits      = torch::empty({static_cast<int64_t>(height) * words_x}, int_options);
    auto col_bits      = torch::empty({static_cast<int64_t>(words_y) * width}, int_options);
    auto* row_bits_ptr = reinterpret_cast<uint32_t*>(row_bits.data_ptr<int>());
    auto* col_bits_ptr = reinterpret_cast<uint32_t*>(col_bits.data_ptr<int>());
    occupancy_bits_kernel<<<dim3(words_x, words_y), dim3(32, 32), 0, stream>>>(
        counts.data_ptr<int>(), row_bits_ptr, col_bits_ptr, width, height, words_x, min_points_per_cell);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    const dim3 fill_threads(32, 8);
    mark_hole_fill_kernel<<<dim3(words_x, (height + fill_threads.y - 1) / fill_threads.y), fill_threads, 0, stream>>>(
        counts.data_ptr<int>(),
        z_sums.data_ptr<float>(),
        has_colors ? color_sums.data_ptr<float>() : nullptr,
        row_bits_ptr,
        col_bits_ptr,
        fillable_mask.data_ptr<uint8_t>(),
        fill_z_sums.data_ptr<float>(),
        has_colors ? fill_color_sums.data_ptr<float>() : nullptr,
        fill_weight_sums.data_ptr<int>(),
        width,
        height,
        words_x,
        words_y,
        min_points_per_cell,
        hole_fill_min_neighbors);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    fillable_ids           = torch::nonzero(fillable_mask).flatten().contiguous();
    const int64_t n_filled = fillable_ids.size(0);

    const int64_t n_vertices = n_occupied + n_filled;
    if (n_vertices < 3) {
        return {
            torch::empty({0, 3}, point_options),
            torch::empty({0, 3}, int_options),
            has_colors ? torch::empty({0, 3}, byte_options) : torch::Tensor(),
        };
    }

    auto vertices       = torch::empty({n_vertices, 3}, point_options);
    auto vertex_colors  = has_colors ? torch::empty({n_vertices, 3}, byte_options) : torch::Tensor();
    auto cell_to_vertex = torch::full({total_cells}, -1, int_options);
    build_vertices_kernel<<<blocks_for(n_occupied), THREADS_PER_BLOCK, 0, stream>>>(
        occupied_ids.data_ptr<int64_t>(),
        counts.data_ptr<int>(),
        z_sums.data_ptr<float>(),
        has_colors ? color_sums.data_ptr<float>() : nullptr,
        vertices.data_ptr<float>(),
        has_colors ? vertex_colors.data_ptr<uint8_t>() : nullptr,
        cell_to_vertex.data_ptr<int>(),
        n_occupied,
        width,
        min_x,
        min_y,
        static_cast<float>(cell_size));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (n_filled > 0) {
        build_filled_vertices_kernel<<<blocks_for(n_filled), THREADS_PER_BLOCK, 0, stream>>>(
            fillable_ids.data_ptr<int64_t>(),
            counts.data_ptr<int>(),
            z_sums.data_ptr<float>(),
            has_colors ? color_sums.data_ptr<float>() : nullptr,
            fill_z_sums.data_ptr<float>(),
            has_colors ? fill_color_sums.data_ptr<float>() : nullptr,
            fill_weight_sums.data_ptr<int>(),
            vertices.data_ptr<float>(),
            has_colors ? vertex_colors.data_ptr<uint8_t>() : nullptr,
            cell_to_vertex.data_ptr<int>(),
            n_filled,
            n_occupied,
            width,
            height,
            min_points_per_cell,
            min_x,
            min_y,
            static_cast<float>(cell_size));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    const int64_t n_2x2_blocks =
        static_cast<int64_t>(std::max(0, width - 1)) * static_cast<int64_t>(std::max(0, height - 1));
    auto triangle_buffer = torch::empty({2 * total_cells, 3}, int_options);
    auto triangle_count  = torch::zeros({1}, int_options);
    auto referenced_mask = torch::zeros({n_vertices}, byte_options);
    if (n_2x2_blocks > 0) {
        build_triangles_kernel<<<blocks_for(n_2x2_blocks), THREADS_PER_BLOCK, 0, stream>>>(
            cell_to_vertex.data_ptr<int>(),
            triangle_buffer.data_ptr<int>(),
            triangle_count.data_ptr<int>(),
            referenced_mask.data_ptr<uint8_t>(),
            n_2x2_blocks,
            width,
            height);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    const int n_triangles = triangle_count[0].item<int>();
    if (n_triangles == 0) {
        return {
            torch::empty({0, 3}, point_options),
            torch::empty({0, 3}, int_options),
            has_colors ? torch::empty({0, 3}, byte_options) : torch::Tensor(),
        };
    }

    auto triangles = triangle_buffer.narrow(0, 0, n_triangles).contiguous();

    auto referenced_ids        = torch::nonzero(referenced_mask).flatten().contiguous();
    const int64_t n_referenced = referenced_ids.size(0);
    auto old_to_new            = torch::full({n_vertices}, -1, int_options);
    build_old_to_new_kernel<<<blocks_for(n_referenced), THREADS_PER_BLOCK, 0, stream>>>(
        referenced_ids.data_ptr<int64_t>(),
        old_to_new.data_ptr<int>(),
        n_referenced);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    remap_triangles_kernel<<<blocks_for(static_cast<int64_t>(n_triangles) * 3), THREADS_PER_BLOCK, 0, stream>>>(
        old_to_new.data_ptr<int>(),
        triangles.data_ptr<int>(),
        static_cast<int64_t>(n_triangles) * 3);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    vertices = vertices.index_select(0, referenced_ids);
    if (has_colors) {
        vertex_colors = vertex_colors.index_select(0, referenced_ids);
    }

    return {vertices, triangles, vertex_colors};
}

std::tuple<torch::Tensor, torch::Tensor> consolidate_flat_grid_mesh_cu(
    const torch::Tensor& vertices,
    const torch::Tensor& triangles,
    const double cell_size) {
    CHECK_INPUT(vertices);
    at::cuda::CUDAGuard device_guard(vertices.device());
    CHECK_INPUT(triangles);
    check_same_device(vertices, triangles, "triangles");
    TORCH_CHECK(vertices.scalar_type() == torch::kFloat32, "vertices must be float32");
    TORCH_CHECK(vertices.dim() == 2 && vertices.size(1) == 3, "vertices must have shape (N, 3)");
    TORCH_CHECK(triangles.scalar_type() == torch::kInt32, "triangles must be int32");
    TORCH_CHECK(triangles.dim() == 2 && triangles.size(1) == 3, "triangles must have shape (T, 3)");
    TORCH_CHECK(cell_size > 0.0, "cell_size must be positive");

    const int64_t n_vertices  = vertices.size(0);
    const int64_t n_triangles = triangles.size(0);
    auto index_options        = vertices.options().dtype(torch::kInt64);
    if (n_vertices == 0 || n_triangles == 0) {
        return {torch::arange(n_vertices, index_options), triangles.clone()};
    }

    auto xy               = vertices.slice(1, 0, 2);
    auto bbox_min_t       = std::get<0>(xy.min(0)).cpu();
    auto bbox_max_t       = std::get<0>(xy.max(0)).cpu();
    const float min_x     = bbox_min_t[0].item<float>();
    const float min_y     = bbox_min_t[1].item<float>();
    const auto padded_dim = [&](float extent) {
        const int64_t last = std::llround(extent / cell_size);
        return (last / MAX_FLAT_BLOCK + 1) * MAX_FLAT_BLOCK + 1;
    };
    const int64_t width64  = padded_dim(bbox_max_t[0].item<float>() - min_x);
    const int64_t height64 = padded_dim(bbox_max_t[1].item<float>() - min_y);
    TORCH_CHECK(width64 * height64 <= std::numeric_limits<int>::max(), "vertex lattice is too large for int32 indexing");
    const int width        = static_cast<int>(width64);
    const int height       = static_cast<int>(height64);
    const int blocks4_x    = (width - 1) / 4;
    const int blocks4      = blocks4_x * ((height - 1) / 4);
    const int blocks2_x    = (width - 1) / 2;
    const int blocks2      = blocks2_x * ((height - 1) / 2);
    const double tolerance = FLAT_BLOCK_TOLERANCE * cell_size;

    auto int_options    = vertices.options().dtype(torch::kInt32);
    auto byte_options   = vertices.options().dtype(torch::kUInt8);
    auto lattice        = torch::empty({n_vertices, 2}, int_options);
    auto lattice_ids    = torch::full({width64 * height64}, -1, int_options);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    scatter_lattice_kernel<<<blocks_for(n_vertices), THREADS_PER_BLOCK, 0, stream>>>(
        vertices.data_ptr<float>(),
        lattice.data_ptr<int>(),
        lattice_ids.data_ptr<int>(),
        n_vertices,
        width,
        min_x,
        min_y,
        static_cast<float>(1.0 / cell_size));
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    auto merged4           = torch::zeros({blocks4}, byte_options);
    auto merged2           = torch::zeros({blocks2}, byte_options);
    const int* ids_ptr     = lattice_ids.data_ptr<int>();
    const float* verts_ptr = vertices.data_ptr<float>();
    mark_flat_blocks_kernel<<<blocks_for(blocks4), THREADS_PER_BLOCK, 0, stream>>>(
        ids_ptr, verts_ptr, nullptr, merged4.data_ptr<uint8_t>(), blocks4_x, blocks4, 0, width, 4, tolerance);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    mark_flat_blocks_kernel<<<blocks_for(blocks2), THREADS_PER_BLOCK, 0, stream>>>(
        ids_ptr, verts_ptr, merged4.data_ptr<uint8_t>(), merged2.data_ptr<uint8_t>(), blocks2_x, blocks2, blocks4_x,
        width, 2, tolerance);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    // Kept ring vertices depend on neighboring blocks, so re-verify until no merged block splits.
    // Splitting only ever removes merges, so this terminates.
    auto keep          = torch::empty({n_vertices}, byte_options);
    auto triangle_kept = torch::empty({n_triangles}, byte_options);
    auto split4        = torch::empty({blocks4}, byte_options);
    auto n_split       = torch::empty({1}, int_options);
    while (true) {
        keep.zero_();
        mark_kept_triangles_kernel<<<blocks_for(n_triangles), THREADS_PER_BLOCK, 0, stream>>>(
            triangles.data_ptr<int>(), lattice.data_ptr<int>(), merged4.data_ptr<uint8_t>(),
            merged2.data_ptr<uint8_t>(), triangle_kept.data_ptr<uint8_t>(), keep.data_ptr<uint8_t>(), n_triangles,
            blocks4_x, blocks2_x);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        mark_block_anchors_kernel<<<blocks_for(blocks4), THREADS_PER_BLOCK, 0, stream>>>(
            ids_ptr, merged4.data_ptr<uint8_t>(), keep.data_ptr<uint8_t>(), blocks4_x, blocks4, width, 4);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        mark_block_anchors_kernel<<<blocks_for(blocks2), THREADS_PER_BLOCK, 0, stream>>>(
            ids_ptr, merged2.data_ptr<uint8_t>(), keep.data_ptr<uint8_t>(), blocks2_x, blocks2, width, 2);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        n_split.zero_();
        split4.zero_();
        verify_flat_blocks_kernel<<<blocks_for(blocks4), THREADS_PER_BLOCK, 0, stream>>>(
            ids_ptr, verts_ptr, keep.data_ptr<uint8_t>(), merged4.data_ptr<uint8_t>(), split4.data_ptr<uint8_t>(),
            n_split.data_ptr<int>(),
            blocks4_x, blocks4, width, 4, tolerance);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        mark_split_subblocks_kernel<<<blocks_for(blocks2), THREADS_PER_BLOCK, 0, stream>>>(
            ids_ptr, verts_ptr, split4.data_ptr<uint8_t>(), merged2.data_ptr<uint8_t>(), blocks2_x, blocks2, blocks4_x,
            width, 2, tolerance);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        verify_flat_blocks_kernel<<<blocks_for(blocks2), THREADS_PER_BLOCK, 0, stream>>>(
            ids_ptr, verts_ptr, keep.data_ptr<uint8_t>(), merged2.data_ptr<uint8_t>(), nullptr, n_split.data_ptr<int>(),
            blocks2_x, blocks2, width, 2, tolerance);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        if (n_split.item<int>() == 0) {
            break;
        }
    }

    auto keep_ids        = torch::nonzero(keep).flatten().contiguous();
    const int64_t n_kept = keep_ids.size(0);
    auto old_to_new      = torch::full({n_vertices}, -1, int_options);
    build_old_to_new_kernel<<<blocks_for(n_kept), THREADS_PER_BLOCK, 0, stream>>>(
        keep_ids.data_ptr<int64_t>(), old_to_new.data_ptr<int>(), n_kept);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    auto emit_fans = [&](const torch::Tensor& merged, int blocks_x, int size) {
        auto merged_ids        = torch::nonzero(merged).flatten().contiguous();
        const int64_t n_merged = merged_ids.size(0);
        auto fans              = torch::full({n_merged * 4 * size, 3}, -1, int_options);
        if (n_merged > 0) {
            emit_block_fans_kernel<<<blocks_for(n_merged), THREADS_PER_BLOCK, 0, stream>>>(
                ids_ptr, merged_ids.data_ptr<int64_t>(), keep.data_ptr<uint8_t>(), old_to_new.data_ptr<int>(),
                fans.data_ptr<int>(), blocks_x, n_merged, width, size);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
        return fans;
    };
    auto fans4 = emit_fans(merged4, blocks4_x, 4);
    auto fans2 = emit_fans(merged2, blocks2_x, 2);

    auto kept_triangles          = triangles.index_select(0, torch::nonzero(triangle_kept).flatten()).contiguous();
    const int64_t n_kept_indices = kept_triangles.numel();
    if (n_kept_indices > 0) {
        remap_triangles_kernel<<<blocks_for(n_kept_indices), THREADS_PER_BLOCK, 0, stream>>>(
            old_to_new.data_ptr<int>(), kept_triangles.data_ptr<int>(), n_kept_indices);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    auto fan_triangles = torch::cat({fans4, fans2}, 0);
    fan_triangles      = fan_triangles.index_select(0, torch::nonzero(fan_triangles.select(1, 0) >= 0).flatten());
    return {keep_ids, torch::cat({kept_triangles, fan_triangles}, 0)};
}

template <typename Index>
torch::Tensor smooth_mesh_along_axis_impl(
    const torch::Tensor& vertices,
    const torch::Tensor& edges,
    const int axis,
    const double smoothness,
    const int num_passes) {
    const int64_t n_vertices = vertices.size(0);
    const int64_t n_edges    = edges.size(0);
    const auto index_options = edges.options().dtype(sizeof(Index) == sizeof(int) ? torch::kInt32 : torch::kInt64);
    auto counts              = torch::zeros({n_vertices + 1}, index_options);
    cudaStream_t stream      = at::cuda::getCurrentCUDAStream();
    count_smoothing_neighbors_kernel<<<blocks_for(n_edges), THREADS_PER_BLOCK, 0, stream>>>(
        edges.data_ptr<int64_t>(), counts.data_ptr<Index>(), n_edges, n_vertices);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    auto offsets = torch::cumsum(counts, 0, counts.scalar_type());
    // Reserve a transposed slot for every short-row position plus a contiguous
    // tail large enough for every directed edge in long rows.
    const int64_t neighbor_capacity = SHORT_NEIGHBOR_CAPACITY * n_vertices + 2 * n_edges;
    auto neighbors                  = torch::empty({neighbor_capacity}, index_options);
    fill_smoothing_neighbors_kernel<<<blocks_for(n_edges), THREADS_PER_BLOCK, 0, stream>>>(
        edges.data_ptr<int64_t>(), offsets.data_ptr<Index>(), counts.data_ptr<Index>(),
        neighbors.data_ptr<Index>(), n_edges, n_vertices);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    auto weights = torch::empty({neighbor_capacity}, vertices.options());
    // Store the three per-vertex work arrays in one contiguous allocation.
    auto state          = torch::empty({3, n_vertices}, vertices.options());
    float* heights      = state.data_ptr<float>();
    float* next_heights = heights + n_vertices;
    float* weight_sums  = next_heights + n_vertices;
    auto out            = torch::empty_like(vertices);
    prepare_smoothing_rows_kernel<<<blocks_for(n_vertices), THREADS_PER_BLOCK, 0, stream>>>(
        vertices.data_ptr<float>(), offsets.data_ptr<Index>(), neighbors.data_ptr<Index>(),
        weights.data_ptr<float>(), weight_sums, heights, out.data_ptr<float>(), n_vertices, axis);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    for (int pass = 0; pass < num_passes; ++pass) {
        const bool last_pass = pass + 1 == num_passes;
        // - Intermediate passes write a contiguous scratch buffer.
        // - The last pass writes directly to the selected output column.
        smooth_neighbor_rows_kernel<<<blocks_for(n_vertices), THREADS_PER_BLOCK, 0, stream>>>(
            offsets.data_ptr<Index>(), neighbors.data_ptr<Index>(), weights.data_ptr<float>(),
            weight_sums, heights, last_pass ? out.data_ptr<float>() + axis : next_heights,
            n_vertices, static_cast<float>(smoothness), last_pass ? 3 : 1);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        std::swap(heights, next_heights);
    }
    return out;
}

torch::Tensor smooth_mesh_along_axis_cu(
    const torch::Tensor& vertices,
    const torch::Tensor& edges,
    const int axis,
    const double smoothness,
    const int num_passes) {
    CHECK_INPUT(vertices);
    at::cuda::CUDAGuard device_guard(vertices.device());
    CHECK_INPUT(edges);
    check_same_device(vertices, edges, "edges");
    TORCH_CHECK(vertices.scalar_type() == torch::kFloat32, "vertices must be float32");
    TORCH_CHECK(vertices.dim() == 2 && vertices.size(1) == 3, "vertices must have shape (N, 3)");
    TORCH_CHECK(edges.scalar_type() == torch::kInt64, "edges must be int64");
    TORCH_CHECK(edges.dim() == 2 && edges.size(1) == 2, "edges must have shape (E, 2)");
    TORCH_CHECK(axis >= 0 && axis < 3, "axis must be 0, 1, or 2");
    TORCH_CHECK(num_passes >= 0, "num_passes must be non-negative");

    const int64_t n_vertices = vertices.size(0);
    const int64_t n_edges    = edges.size(0);
    if (n_vertices == 0 || n_edges == 0 || num_passes == 0) {
        return vertices.clone();
    }

    // Select 32-bit adjacency only when:
    // - three coordinates per vertex fit a signed offset
    // - two directed entries per edge fit a signed offset
    if (n_vertices <= std::numeric_limits<int>::max() / 3 && n_edges <= std::numeric_limits<int>::max() / 2) {
        return smooth_mesh_along_axis_impl<int>(vertices, edges, axis, smoothness, num_passes);
    }
    return smooth_mesh_along_axis_impl<int64_t>(vertices, edges, axis, smoothness, num_passes);
}

torch::Tensor compute_vertex_normals_cu(
    const torch::Tensor& vertices,
    const torch::Tensor& triangles) {
    CHECK_INPUT(vertices);
    at::cuda::CUDAGuard device_guard(vertices.device());
    CHECK_INPUT(triangles);
    check_same_device(vertices, triangles, "triangles");
    TORCH_CHECK(vertices.scalar_type() == torch::kFloat32, "vertices must be float32");
    TORCH_CHECK(vertices.dim() == 2 && vertices.size(1) == 3, "vertices must have shape (N, 3)");
    TORCH_CHECK(triangles.scalar_type() == torch::kInt32, "triangles must be int32");
    TORCH_CHECK(triangles.dim() == 2 && triangles.size(1) == 3, "triangles must have shape (T, 3)");

    const int64_t n_vertices  = vertices.size(0);
    const int64_t n_triangles = triangles.size(0);
    auto normals              = torch::zeros_like(vertices);
    if (n_vertices == 0 || n_triangles == 0) {
        return normals;
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    accumulate_face_normals_kernel<<<blocks_for(n_triangles), THREADS_PER_BLOCK, 0, stream>>>(
        vertices.data_ptr<float>(),
        triangles.data_ptr<int>(),
        normals.data_ptr<float>(),
        n_triangles,
        n_vertices);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    normalize_normals_kernel<<<blocks_for(n_vertices), THREADS_PER_BLOCK, 0, stream>>>(
        normals.data_ptr<float>(),
        n_vertices);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return normals;
}

torch::Tensor find_ground_compatible_points_cu(
    const torch::Tensor& points,
    const torch::Tensor& normals,
    const torch::Tensor& ground_control_point,
    const torch::Tensor& ref_normal,
    const double max_distance,
    const double max_angle_deg) {
    CHECK_INPUT(points);
    at::cuda::CUDAGuard device_guard(points.device());
    CHECK_INPUT(normals);
    CHECK_INPUT(ground_control_point);
    CHECK_INPUT(ref_normal);
    check_same_device(points, normals, "normals");
    check_same_device(points, ground_control_point, "ground_control_point");
    check_same_device(points, ref_normal, "ref_normal");
    TORCH_CHECK(points.scalar_type() == torch::kFloat32, "points must be float32");
    TORCH_CHECK(normals.scalar_type() == torch::kFloat32, "normals must be float32");
    TORCH_CHECK(ground_control_point.scalar_type() == torch::kFloat32, "ground_control_point must be float32");
    TORCH_CHECK(ref_normal.scalar_type() == torch::kFloat32, "ref_normal must be float32");
    TORCH_CHECK(points.dim() == 2 && points.size(1) == 3, "points must have shape (N, 3)");
    TORCH_CHECK(normals.sizes() == points.sizes(), "normals must have shape (N, 3)");
    TORCH_CHECK(ground_control_point.numel() == 3, "ground_control_point must contain 3 values");
    TORCH_CHECK(ref_normal.numel() == 3, "ref_normal must contain 3 values");
    TORCH_CHECK(max_distance > 0.0, "max_distance must be positive");
    TORCH_CHECK(max_angle_deg > 0.0 && max_angle_deg <= 180.0, "max_angle_deg must be in (0, 180]");

    const int64_t n_points = points.size(0);
    auto out               = torch::empty({n_points}, points.options().dtype(torch::kBool));
    if (n_points == 0) {
        return out;
    }

    cudaStream_t stream       = at::cuda::getCurrentCUDAStream();
    const float min_cos_angle = cosf(static_cast<float>(max_angle_deg) * DEG_TO_RAD);
    ground_compatible_kernel<<<grid_stride_blocks_for(n_points), THREADS_PER_BLOCK, 0, stream>>>(
        points.data_ptr<float>(),
        normals.data_ptr<float>(),
        ground_control_point.contiguous().data_ptr<float>(),
        ref_normal.contiguous().data_ptr<float>(),
        out.data_ptr<bool>(),
        n_points,
        static_cast<float>(max_distance),
        min_cos_angle);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> detect_dominant_plane_cu(
    const torch::Tensor& points,
    const torch::Tensor& normals,
    const torch::Tensor& hypothesis_indices,
    const torch::Tensor& eval_indices,
    const double distance_threshold,
    const double angle_threshold_deg) {
    CHECK_INPUT(points);
    at::cuda::CUDAGuard device_guard(points.device());
    CHECK_INPUT(normals);
    CHECK_INPUT(hypothesis_indices);
    CHECK_INPUT(eval_indices);
    check_same_device(points, normals, "normals");
    check_same_device(points, hypothesis_indices, "hypothesis_indices");
    check_same_device(points, eval_indices, "eval_indices");
    TORCH_CHECK(points.scalar_type() == torch::kFloat32, "points must be float32");
    TORCH_CHECK(normals.scalar_type() == torch::kFloat32, "normals must be float32");
    TORCH_CHECK(hypothesis_indices.scalar_type() == torch::kInt64, "hypothesis_indices must be int64");
    TORCH_CHECK(eval_indices.scalar_type() == torch::kInt64, "eval_indices must be int64");
    TORCH_CHECK(points.dim() == 2 && points.size(1) == 3, "points must have shape (N, 3)");
    TORCH_CHECK(normals.sizes() == points.sizes(), "normals must have shape (N, 3)");
    TORCH_CHECK(hypothesis_indices.dim() == 1, "hypothesis_indices must be 1D");
    TORCH_CHECK(eval_indices.dim() == 1, "eval_indices must be 1D");
    TORCH_CHECK(hypothesis_indices.numel() > 0, "hypothesis_indices must not be empty");
    TORCH_CHECK(eval_indices.numel() > 0, "eval_indices must not be empty");
    TORCH_CHECK(distance_threshold > 0.0, "distance_threshold must be positive");
    TORCH_CHECK(angle_threshold_deg > 0.0 && angle_threshold_deg <= 90.0,
                "angle_threshold_deg must be in (0, 90]");

    const int64_t n_points      = points.size(0);
    const int64_t n_hypotheses  = hypothesis_indices.size(0);
    const int64_t n_eval_points = eval_indices.size(0);
    auto float_options          = points.options();
    auto plane_normals          = torch::empty({n_hypotheses, 3}, float_options);
    auto plane_offsets          = torch::empty({n_hypotheses}, float_options);
    auto normal_lengths         = torch::empty({n_hypotheses}, float_options);
    auto scores                 = torch::empty({n_hypotheses}, float_options);
    auto best_normal            = torch::empty({3}, float_options);
    auto best_offset            = torch::empty({1}, float_options);
    auto inlier_mask            = torch::empty({n_points}, points.options().dtype(torch::kBool));
    cudaStream_t stream         = at::cuda::getCurrentCUDAStream();

    build_plane_hypotheses_kernel<<<blocks_for(n_hypotheses), THREADS_PER_BLOCK, 0, stream>>>(
        points.data_ptr<float>(),
        normals.data_ptr<float>(),
        hypothesis_indices.data_ptr<int64_t>(),
        plane_normals.data_ptr<float>(),
        plane_offsets.data_ptr<float>(),
        normal_lengths.data_ptr<float>(),
        n_hypotheses,
        n_points);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    score_plane_hypotheses_kernel<<<static_cast<int>(n_hypotheses), THREADS_PER_BLOCK, 0, stream>>>(
        points.data_ptr<float>(),
        normals.data_ptr<float>(),
        eval_indices.data_ptr<int64_t>(),
        plane_normals.data_ptr<float>(),
        plane_offsets.data_ptr<float>(),
        normal_lengths.data_ptr<float>(),
        scores.data_ptr<float>(),
        n_eval_points,
        n_points,
        static_cast<float>(distance_threshold),
        static_cast<float>(angle_threshold_deg));
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    select_best_plane_kernel<<<1, 1, 0, stream>>>(
        plane_normals.data_ptr<float>(),
        plane_offsets.data_ptr<float>(),
        scores.data_ptr<float>(),
        best_normal.data_ptr<float>(),
        best_offset.data_ptr<float>(),
        n_hypotheses);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    mark_plane_inliers_kernel<<<blocks_for(n_points), THREADS_PER_BLOCK, 0, stream>>>(
        points.data_ptr<float>(),
        normals.data_ptr<float>(),
        best_normal.data_ptr<float>(),
        best_offset.data_ptr<float>(),
        inlier_mask.data_ptr<bool>(),
        n_points,
        static_cast<float>(distance_threshold),
        static_cast<float>(angle_threshold_deg));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {best_normal, best_offset, inlier_mask};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> detect_dominant_plane_batched_cu(
    const torch::Tensor& points,
    const torch::Tensor& normals,
    const torch::Tensor& hypothesis_indices,
    const torch::Tensor& eval_indices,
    const torch::Tensor& pack_info,
    const double distance_threshold,
    const double angle_threshold_deg) {
    CHECK_INPUT(points);
    at::cuda::CUDAGuard device_guard(points.device());
    CHECK_INPUT(normals);
    CHECK_INPUT(hypothesis_indices);
    CHECK_INPUT(eval_indices);
    CHECK_INPUT(pack_info);
    check_same_device(points, normals, "normals");
    check_same_device(points, hypothesis_indices, "hypothesis_indices");
    check_same_device(points, eval_indices, "eval_indices");
    check_same_device(points, pack_info, "pack_info");
    TORCH_CHECK(points.scalar_type() == torch::kFloat32, "points must be float32");
    TORCH_CHECK(normals.scalar_type() == torch::kFloat32, "normals must be float32");
    TORCH_CHECK(hypothesis_indices.scalar_type() == torch::kInt64, "hypothesis_indices must be int64");
    TORCH_CHECK(eval_indices.scalar_type() == torch::kInt64, "eval_indices must be int64");
    TORCH_CHECK(pack_info.scalar_type() == torch::kInt64, "pack_info must be int64");
    TORCH_CHECK(points.dim() == 2 && points.size(1) == 3, "points must have shape (N, 3)");
    TORCH_CHECK(normals.sizes() == points.sizes(), "normals must have shape (N, 3)");
    TORCH_CHECK(hypothesis_indices.dim() == 1, "hypothesis_indices must be 1D");
    TORCH_CHECK(eval_indices.dim() == 1, "eval_indices must be 1D");
    TORCH_CHECK(pack_info.dim() == 2 && pack_info.size(1) == PACK_INFO_COLUMNS,
                "pack_info must have shape (B, 6)");
    TORCH_CHECK(pack_info.size(0) > 0, "pack_info must not be empty");
    TORCH_CHECK(hypothesis_indices.numel() > 0, "hypothesis_indices must not be empty");
    TORCH_CHECK(eval_indices.numel() > 0, "eval_indices must not be empty");
    TORCH_CHECK(distance_threshold > 0.0, "distance_threshold must be positive");
    TORCH_CHECK(angle_threshold_deg > 0.0 && angle_threshold_deg <= 90.0,
                "angle_threshold_deg must be in (0, 90]");

    const int64_t n_points     = points.size(0);
    const int64_t n_hypotheses = hypothesis_indices.size(0);
    const int64_t n_packs      = pack_info.size(0);
    const auto pack_info_cpu   = pack_info.cpu().contiguous();
    const auto* pack_data      = pack_info_cpu.data_ptr<int64_t>();
    for (int64_t pack_idx = 0; pack_idx < n_packs; ++pack_idx) {
        const auto* pack               = pack_data + pack_idx * PACK_INFO_COLUMNS;
        const int64_t point_start      = pack[POINT_START_COLUMN];
        const int64_t point_count      = pack[POINT_COUNT_COLUMN];
        const int64_t hypothesis_start = pack[HYPOTHESIS_START_COLUMN];
        const int64_t hypothesis_count = pack[HYPOTHESIS_COUNT_COLUMN];
        const int64_t eval_start       = pack[EVAL_START_COLUMN];
        const int64_t eval_count       = pack[EVAL_COUNT_COLUMN];
        TORCH_CHECK(
            point_start >= 0 && point_count >= 0 && point_start <= n_points - point_count,
            "pack_info row ",
            pack_idx,
            " has an invalid point range");
        TORCH_CHECK(
            hypothesis_start >= 0 && hypothesis_count > 0 && hypothesis_start <= n_hypotheses - hypothesis_count,
            "pack_info row ",
            pack_idx,
            " has an invalid hypothesis range");
        TORCH_CHECK(
            eval_start >= 0 && eval_count >= 0 && eval_start <= eval_indices.size(0) - eval_count,
            "pack_info row ",
            pack_idx,
            " has an invalid eval range");
    }
    auto float_options  = points.options();
    auto plane_normals  = torch::empty({n_hypotheses, 3}, float_options);
    auto plane_offsets  = torch::empty({n_hypotheses}, float_options);
    auto normal_lengths = torch::empty({n_hypotheses}, float_options);
    auto scores         = torch::empty({n_hypotheses}, float_options);
    auto best_normals   = torch::empty({n_packs, 3}, float_options);
    auto best_offsets   = torch::empty({n_packs}, float_options);
    auto inlier_mask    = torch::empty({n_points}, points.options().dtype(torch::kBool));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    build_plane_hypotheses_kernel<<<blocks_for(n_hypotheses), THREADS_PER_BLOCK, 0, stream>>>(
        points.data_ptr<float>(),
        normals.data_ptr<float>(),
        hypothesis_indices.data_ptr<int64_t>(),
        plane_normals.data_ptr<float>(),
        plane_offsets.data_ptr<float>(),
        normal_lengths.data_ptr<float>(),
        n_hypotheses,
        n_points);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    score_plane_hypotheses_batched_kernel<<<static_cast<int>(n_hypotheses), THREADS_PER_BLOCK, 0, stream>>>(
        points.data_ptr<float>(),
        normals.data_ptr<float>(),
        eval_indices.data_ptr<int64_t>(),
        pack_info.data_ptr<int64_t>(),
        plane_normals.data_ptr<float>(),
        plane_offsets.data_ptr<float>(),
        normal_lengths.data_ptr<float>(),
        scores.data_ptr<float>(),
        n_packs,
        n_points,
        static_cast<float>(distance_threshold),
        static_cast<float>(angle_threshold_deg));
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    select_best_planes_batched_kernel<<<static_cast<int>(n_packs), 1, 0, stream>>>(
        pack_info.data_ptr<int64_t>(),
        plane_normals.data_ptr<float>(),
        plane_offsets.data_ptr<float>(),
        scores.data_ptr<float>(),
        best_normals.data_ptr<float>(),
        best_offsets.data_ptr<float>(),
        n_packs);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    mark_plane_inliers_batched_kernel<<<blocks_for(n_points), THREADS_PER_BLOCK, 0, stream>>>(
        points.data_ptr<float>(),
        normals.data_ptr<float>(),
        pack_info.data_ptr<int64_t>(),
        best_normals.data_ptr<float>(),
        best_offsets.data_ptr<float>(),
        inlier_mask.data_ptr<bool>(),
        n_points,
        n_packs,
        static_cast<float>(distance_threshold),
        static_cast<float>(angle_threshold_deg));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {best_normals, best_offsets, inlier_mask};
}
