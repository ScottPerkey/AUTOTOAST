#include "hip_corridor_grid.h"
/* Procedural GPU spatial grid; every triangle is binned by its full AABB. */
#include <float.h>
#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>
__device__ float corridor_dot(const float *a, const float *b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
__device__ float corridor_segment_sq(const float *p, const float *a,
                                     const float *b) {
  float ab[3], ap[3], r[3];
  for (int j = 0; j < 3; j++) {
    ab[j] = b[j] - a[j];
    ap[j] = p[j] - a[j];
  }
  float den = corridor_dot(ab, ab),
        t = den > 0 ? corridor_dot(ab, ap) / den : 0;
  t = fminf(fmaxf(t, 0), 1);
  for (int j = 0; j < 3; j++)
    r[j] = ap[j] - t * ab[j];
  return corridor_dot(r, r);
}
__device__ float corridor_triangle_sq(const float *p, const float *t) {
  const float *a = t, *b = t + 3, *c = t + 6;
  float ab[3], ac[3], ap[3], normal[3], r[3];
  for (int j = 0; j < 3; j++) {
    ab[j] = b[j] - a[j];
    ac[j] = c[j] - a[j];
    ap[j] = p[j] - a[j];
  }
  normal[0] = ab[1] * ac[2] - ab[2] * ac[1];
  normal[1] = ab[2] * ac[0] - ab[0] * ac[2];
  normal[2] = ab[0] * ac[1] - ab[1] * ac[0];
  float d00 = corridor_dot(ab, ab), d01 = corridor_dot(ab, ac),
        d11 = corridor_dot(ac, ac);
  float d20 = corridor_dot(ap, ab), d21 = corridor_dot(ap, ac),
        den = d00 * d11 - d01 * d01;
  if (den > 1e-12f) {
    float u = (d11 * d20 - d01 * d21) / den, v = (d00 * d21 - d01 * d20) / den;
    if (u >= 0 && v >= 0 && u + v <= 1) {
      for (int j = 0; j < 3; j++)
        r[j] = ap[j] - u * ab[j] - v * ac[j];
      return corridor_dot(r, r);
    }
  }
  return fminf(
      corridor_segment_sq(p, a, b),
      fminf(corridor_segment_sq(p, b, c), corridor_segment_sq(p, c, a)));
}

#include <stdlib.h>
struct CorridorGrid {
  float *triangles, *base, *bound;
  int32_t *owners, *heads, *node_triangle, *node_next, *counters;
  int triangle_capacity, node_capacity, point_capacity, triangle_count, nx, ny,
      nz;
  float origin[3], cell;
};
__global__ void grid_insert(CorridorGrid g, int start, int count) {
  int j = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (j >= count)
    return;
  int ti = start + j;
  const float *t = g.triangles + 9 * ti;
  int lo[3], hi[3], dims[3] = {g.nx, g.ny, g.nz};
  for (int a = 0; a < 3; a++) {
    float lower = fminf(t[a], fminf(t[3 + a], t[6 + a])),
          upper = fmaxf(t[a], fmaxf(t[3 + a], t[6 + a]));
    lo[a] = (int)floorf((lower - g.origin[a]) / g.cell);
    hi[a] = (int)floorf((upper - g.origin[a]) / g.cell);
    if (lo[a] < 0 || hi[a] >= dims[a]) {
      atomicExch(g.counters + 1, 1);
      return;
    }
  }
  for (int z = lo[2]; z <= hi[2]; z++)
    for (int y = lo[1]; y <= hi[1]; y++)
      for (int x = lo[0]; x <= hi[0]; x++) {
        int node = atomicAdd(g.counters, 1);
        if (node >= g.node_capacity) {
          atomicExch(g.counters + 1, 1);
          return;
        }
        int cell = (z * g.ny + y) * g.nx + x;
        g.node_triangle[node] = ti;
        g.node_next[node] = atomicExch(g.heads + cell, node);
      }
}
extern "C" void corridor_grid_destroy(CorridorGrid *g) {
  if (!g)
    return;
#define GRID_FREE(p)                                                           \
  do {                                                                         \
    if (g->p) {                                                                \
      hipError_t ignored = hipFree(g->p);                                      \
      (void)ignored;                                                           \
    }                                                                          \
  } while (0)
  GRID_FREE(bound);
  GRID_FREE(base);
  GRID_FREE(counters);
  GRID_FREE(node_next);
  GRID_FREE(node_triangle);
  GRID_FREE(heads);
  GRID_FREE(owners);
  GRID_FREE(triangles);
#undef GRID_FREE
  free(g);
}
extern "C" int corridor_grid_create(int tc, int nc, int pc, const float *origin,
                                    const int32_t *dims, float cell,
                                    CorridorGrid **output) {
  if (!output || !origin || !dims || tc < 1 || nc < 1 || pc < 1 || cell < 8 ||
      !isfinite(cell) || dims[0] < 1 || dims[1] < 1 || dims[2] < 1)
    return -1;
  *output = NULL;
  CorridorGrid *g = (CorridorGrid *)calloc(1, sizeof(CorridorGrid));
  if (!g)
    return -2;
  g->triangle_capacity = tc;
  g->node_capacity = nc;
  g->point_capacity = pc;
  g->nx = dims[0];
  g->ny = dims[1];
  g->nz = dims[2];
  g->cell = cell;
  for (int a = 0; a < 3; a++)
    g->origin[a] = origin[a];
  hipError_t e = hipSuccess;
#define GRID_ALLOC(p, b)                                                       \
  do {                                                                         \
    e = hipMalloc((void **)&g->p, b);                                          \
    if (e != hipSuccess)                                                       \
      goto fail;                                                               \
  } while (0)
  GRID_ALLOC(triangles, (size_t)tc * 9 * 4);
  GRID_ALLOC(owners, (size_t)tc * 4);
  GRID_ALLOC(heads, (size_t)g->nx * g->ny * g->nz * 4);
  GRID_ALLOC(node_triangle, (size_t)nc * 4);
  GRID_ALLOC(node_next, (size_t)nc * 4);
  GRID_ALLOC(counters, 8);
  GRID_ALLOC(base, (size_t)pc * 3 * 4);
  GRID_ALLOC(bound, (size_t)pc * 4);
  e = hipMemset(g->heads, 255, (size_t)g->nx * g->ny * g->nz * 4);
  if (e != hipSuccess)
    goto fail;
  e = hipMemset(g->counters, 0, 8);
  if (e != hipSuccess)
    goto fail;
  *output = g;
  return 0;
fail:
  corridor_grid_destroy(g);
  return (int)e;
#undef GRID_ALLOC
}
extern "C" int corridor_grid_append(CorridorGrid *g, int count,
                                    const float *triangles,
                                    const int32_t *owners) {
  if (!g || count < 0 || count > g->triangle_capacity - g->triangle_count ||
      (!triangles && count) || (!owners && count))
    return -1;
  if (!count)
    return 0;
  int start = g->triangle_count;
  hipError_t e;
  e = hipMemcpy(g->triangles + (size_t)start * 9, triangles,
                (size_t)count * 9 * 4, hipMemcpyHostToDevice);
  if (e != hipSuccess)
    return (int)e;
  e = hipMemcpy(g->owners + start, owners, (size_t)count * 4,
                hipMemcpyHostToDevice);
  if (e != hipSuccess)
    return (int)e;
  hipLaunchKernelGGL(grid_insert,
                     ((dim3){(unsigned int)(count + 127) / 128, 1, 1}),
                     ((dim3){128, 1, 1}), 0, 0, *g, start, count);
  e = hipGetLastError();
  if (e != hipSuccess)
    return (int)e;
  int failure = 0;
  e = hipMemcpy(&failure, g->counters + 1, 4, hipMemcpyDeviceToHost);
  if (e != hipSuccess)
    return (int)e;
  if (failure)
    return -3;
  g->triangle_count += count;
  return 0;
}
/* Read-only final geometry audit; conservative nearest foreign-triangle
 * distance up to one cell. An unvisited AABB is at least one cell from the
 * query point. */
static __device__ float grid_distance(CorridorGrid g, const float *p, int owner) {
  if (!isfinite(p[0]) || !isfinite(p[1]) || !isfinite(p[2]) ||
      p[0] < g.origin[0] || p[1] < g.origin[1] || p[2] < g.origin[2] ||
      p[0] >= g.origin[0] + g.nx * g.cell ||
      p[1] >= g.origin[1] + g.ny * g.cell ||
      p[2] >= g.origin[2] + g.nz * g.cell) {
    return -FLT_MAX;
  }
  int cx = (int)floorf((p[0] - g.origin[0]) / g.cell),
      cy = (int)floorf((p[1] - g.origin[1]) / g.cell),
      cz = (int)floorf((p[2] - g.origin[2]) / g.cell);
  float minimum = g.cell * g.cell;
  for (int z = cz - 1; z <= cz + 1; z++)
    for (int y = cy - 1; y <= cy + 1; y++)
      for (int x = cx - 1; x <= cx + 1; x++) {
        if (x < 0 || x >= g.nx || y < 0 || y >= g.ny || z < 0 || z >= g.nz)
          continue;
        int node = g.heads[(z * g.ny + y) * g.nx + x];
        while (node >= 0) {
          int ti = g.node_triangle[node];
          if (owner < 0 || g.owners[ti] != owner)
            minimum =
                fminf(minimum, corridor_triangle_sq(p, g.triangles + 9 * ti));
          node = g.node_next[node];
        }
      }
  return sqrtf(fmaxf(minimum, 0));
}
__global__ void grid_distance_kernel(CorridorGrid g, int n, int owner) {
  int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (i < n)
    g.bound[i] = grid_distance(g,g.base+3*i,owner);
}

extern "C" int corridor_grid_distance(CorridorGrid *g, int count,
                                      const float *points, int owner,
                                      float *distance) {
  if (!g || !points || !distance || count < 1 || count > g->point_capacity)
    return -1;
  hipError_t e =
      hipMemcpy(g->base, points, (size_t)count * 3 * 4, hipMemcpyHostToDevice);
  if (e != hipSuccess)
    return (int)e;
  hipLaunchKernelGGL(grid_distance_kernel,
                     ((dim3){(unsigned int)(count + 127) / 128, 1, 1}),
                     ((dim3){128, 1, 1}), 0, 0, *g, count, owner);
  e = hipGetLastError();
  if (e != hipSuccess)
    return (int)e;
  return (int)hipMemcpy(distance, g->bound, (size_t)count * 4,
                        hipMemcpyDeviceToHost);
}

static __global__ void grid_triangle_min(CorridorGrid g, const float *tri, int count,
                                          int owner, float *bounds) {
  int lane = threadIdx.x, id = blockIdx.x*blockDim.x+lane;
  __shared__ float scratch[256];
  const float *t = tri+9*(size_t)min(id,count-1);
  float edge = 0;
  if (id < count) {
    for (int j = 0; j < 3; ++j) {
      const float *a = t+3*j, *b = t+3*((j+1)%3);
      float x = a[0]-b[0], y = a[1]-b[1], z = a[2]-b[2];
      edge = fmaxf(edge,sqrtf(__fadd_rn(__fadd_rn(x*x,y*y),z*z)));
    }
  }
  scratch[lane] = edge;
  __syncthreads();
  for (int stride = 128; stride; stride /= 2) {
    if (lane < stride) scratch[lane] = fmaxf(scratch[lane],scratch[lane+stride]);
    __syncthreads();
  }
  int subdivisions = max(1,(int)ceil((double)scratch[0]/0.75));
  __syncthreads();
  if (subdivisions > 64) {
    if (!lane) bounds[blockIdx.x] = -INFINITY;
    return;
  }
  float minimum = INFINITY;
  if (id < count) {
    for (int u = 0; u <= subdivisions; ++u)
      for (int v = 0; v <= subdivisions-u; ++v) {
        float p[3];
        for (int k = 0; k < 3; ++k)
          p[k] = (float)((double)t[k]+((double)u/subdivisions)*(t[3+k]-t[k])
                                      +((double)v/subdivisions)*(t[6+k]-t[k]));
        minimum = fminf(minimum,grid_distance(g,p,owner));
      }
    minimum = (minimum-edge/subdivisions)-0.002f;
  }
  scratch[lane] = minimum;
  __syncthreads();
  for (int stride = 128; stride; stride /= 2) {
    if (lane < stride) scratch[lane] = fminf(scratch[lane],scratch[lane+stride]);
    __syncthreads();
  }
  if (!lane) bounds[blockIdx.x] = scratch[0];
}

extern "C" int corridor_grid_triangle_min(CorridorGrid *g, const float *triangles,
                                           int count, int owner, float *minimum) {
  if (!g || !triangles || !minimum || count < 1 ||
      count > g->triangle_capacity-g->triangle_count) return -1;
  // The space reserved for triangles from the candidate sheet is still empty.
  float *input = g->triangles+9*(size_t)g->triangle_count;
  hipError_t e = hipMemcpy(input,triangles,(size_t)count*9*sizeof(float),hipMemcpyHostToDevice);
  if (e != hipSuccess) return (int)e;
  float values[4096];
  int block_limit = min(g->point_capacity,4096);
  *minimum = INFINITY;
  for (int start = 0; start < count;) {
    int n = min(count-start,block_limit*256), blocks = (n-1)/256+1;
    grid_triangle_min<<<blocks,256>>>(*g,input+9*(size_t)start,n,owner,g->bound);
    e = hipGetLastError();
    if (e != hipSuccess) return (int)e;
    e = hipMemcpy(values,g->bound,blocks*sizeof(float),hipMemcpyDeviceToHost);
    if (e != hipSuccess) return (int)e;
    for (int i = 0; i < blocks; ++i) *minimum = fminf(*minimum,values[i]);
    start += n;
  }
  return 0;
}
