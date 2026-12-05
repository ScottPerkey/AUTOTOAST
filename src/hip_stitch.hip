#include "hip_stitch.h"
#include <hip/hip_runtime.h>
#include <math.h>

#define HIP_CHECK(call) do { hipError_t status = (call); if (status != hipSuccess) return status; } while (0)

template <typename T> struct Buffer {
  T *ptr = nullptr;
  ~Buffer() { if (ptr) (void)hipFree(ptr); }
  hipError_t allocate(size_t n) { return hipMalloc(&ptr, n * sizeof(T)); }
  hipError_t upload(const T *source, size_t n) {
    HIP_CHECK(allocate(n));
    return hipMemcpy(ptr, source, n * sizeof(T), hipMemcpyHostToDevice);
  }
  hipError_t download(T *dest, size_t n) {
    return hipMemcpy(dest, ptr, n * sizeof(T), hipMemcpyDeviceToHost);
  }
};

static __device__ int64_t cell_key(int x, int y, int z) {
  const int64_t bias = 1 << 20;
  return ((x + bias) << 42) | ((y + bias) << 21) | (z + bias);
}

static __device__ float3 difference(float3 a, float3 b) {
  return make_float3(a.x-b.x, a.y-b.y, a.z-b.z);
}

static __device__ float inner(float3 a, float3 b) {
  return a.x*b.x + a.y*b.y + a.z*b.z;
}

static __device__ float3 area_vector(float3 a, float3 b) {
  return make_float3(a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x);
}

// Inputs are relative to the first corner, preserving sub-voxel precision.
static __device__ float3 closest_barycentric(float3 p, float3 u, float3 v) {
  float uu = inner(u,u), uv = inner(u,v), vv = inner(v,v);
  float pu = inner(p,u), pv = inner(p,v), det = uu*vv-uv*uv;
  if (det > 1e-10f) {
    float b = (pu*vv-pv*uv)/det, c = (pv*uu-pu*uv)/det;
    if (b >= 0 && c >= 0 && b+c <= 1) return make_float3(b,c,0);
  }
  float3 edge[] = {u, v, difference(v,u)};
  float3 offset[] = {p, p, difference(p,u)};
  float best = INFINITY;
  float3 result = {};
  for (int k = 0; k < 3; ++k) {
    float t = fminf(1.f, fmaxf(0.f, inner(edge[k],offset[k]) /
                            fmaxf(1e-10f,inner(edge[k],edge[k]))));
    float3 e = edge[k];
    float3 d = difference(offset[k], make_float3(t*e.x,t*e.y,t*e.z));
    float squared = inner(d,d);
    if (squared < best) {
      best = squared;
      result = k == 0 ? make_float3(t,0,0) :
               k == 1 ? make_float3(0,t,0) : make_float3(1-t,t,0);
    }
  }
  return result;
}

static __global__ void match_surface(const float3 *xyz, const int64_t *keys,
                                    const int32_t *anchors, int n, int w,
                                    const float3 *query, int nq, float radius,
                                    float cell, float *result) {
  int i = blockIdx.x*blockDim.x+threadIdx.x;
  if (i >= nq) return;
  float3 q = query[i];
  int cx = (int)floorf(q.x/cell), cy = (int)floorf(q.y/cell), cz = (int)floorf(q.z/cell);
  float best = radius*radius;
  float *out = result+7*i;
  out[0] = INFINITY;
  for (int dx = -1; dx <= 1; ++dx)
    for (int dy = -1; dy <= 1; ++dy)
      for (int dz = -1; dz <= 1; ++dz) {
        int64_t key = cell_key(cx+dx,cy+dy,cz+dz);
        int lo = 0, hi = n;
        while (lo < hi) {
          int mid = lo+(hi-lo)/2;
          if (keys[mid] < key) lo = mid+1;
          else hi = mid;
        }
        for (int j = lo; j < n && keys[j] == key; ++j) {
          int a = anchors[j];
          float3 p = difference(q,xyz[a]);
          if (inner(p,p) > cell*cell) continue;
          float3 diagonal = difference(xyz[a+w+1],xyz[a]);
          for (int t = 0; t < 2; ++t) {
            float3 u = t ? diagonal : difference(xyz[a+1],xyz[a]);
            float3 v = t ? difference(xyz[a+w],xyz[a]) : diagonal;
            float3 normal = area_vector(u,v);
            float area2 = inner(normal,normal);
            if (area2 <= 1e-10f) continue;
            float3 bc = closest_barycentric(p,u,v);
            float3 d = difference(p,make_float3(bc.x*u.x+bc.y*v.x,
                                                  bc.x*u.y+bc.y*v.y,
                                                  bc.x*u.z+bc.y*v.z));
            float squared = inner(d,d);
            if (squared >= best) continue;
            best = squared;
            float inv = rsqrtf(area2);
            float height = inner(d,normal)*inv;
            out[0] = sqrtf(squared);
            out[1] = sqrtf(fmaxf(0.f,squared-height*height));
            out[2] = a%w + bc.x + (t ? 0 : bc.y);
            out[3] = a/w + bc.y + (t ? bc.x : 0);
            out[4] = normal.x*inv;
            out[5] = normal.y*inv;
            out[6] = normal.z*inv;
          }
        }
      }
}

extern "C" int stitch_match_surface(const float *xyz, int count, int width,
                                    const int64_t *keys, const int32_t *anchors, int n,
                                    const float *query, int nq, float radius, float cell,
                                    float *result) {
  if (count <= 0 || width < 2 || n <= 0 || nq <= 0 || radius <= 0 || cell < radius)
    return hipErrorInvalidValue;
  Buffer<float3> p, q;
  Buffer<float> out;
  Buffer<int64_t> k;
  Buffer<int32_t> a;
  HIP_CHECK(p.upload((const float3 *)xyz,count));
  HIP_CHECK(q.upload((const float3 *)query,nq));
  HIP_CHECK(k.upload(keys,n));
  HIP_CHECK(a.upload(anchors,n));
  HIP_CHECK(out.allocate(7ull*nq));
  match_surface<<<(nq-1)/256+1,256>>>(p.ptr,k.ptr,a.ptr,n,width,q.ptr,nq,radius,cell,out.ptr);
  HIP_CHECK(hipGetLastError());
  return out.download(result,7ull*nq);
}

static __device__ bool spacing_ok(float3 a, float3 b, float min_sq, float max_sq) {
  float3 edge = difference(a, b);
  float squared = inner(edge, edge);
  return squared >= min_sq && squared <= max_sq;
}

static __device__ bool shear_ok(float3 a, float3 b, float3 d, float cosine) {
  float3 u = difference(b, a), v = difference(d, a);
  float uv = inner(u, v);
  return uv*uv <= cosine*cosine*inner(u,u)*inner(v,v);
}

static __device__ bool present(const uint8_t *mask, int h, int w, int y, int x) {
  return y >= 0 && x >= 0 && y < h && x < w && mask[y*w+x];
}

static __device__ bool bad_geometry(const float3 *xyz, const uint8_t *mask,
                                    const uint8_t *fold,
                                      int h, int w, int y, int x, float cosine, float min_sq, float max_sq) {
  int i = y*w+x;
  for (int direction = -1; direction <= 1; direction += 2) {
    if (present(mask,h,w,y,x+direction) && !spacing_ok(xyz[i],xyz[i+direction],min_sq,max_sq))
      return true;
    if (present(mask,h,w,y+direction,x) && !spacing_ok(xyz[i],xyz[i+direction*w],min_sq,max_sq))
      return true;
  }
  for (int yy = max(0,y-1); yy <= min(y,h-2); ++yy)
    for (int xx = max(0,x-1); xx <= min(x,w-2); ++xx) {
      int j = yy*w+xx;
      if (mask[j] && mask[j+1] && mask[j+w] && mask[j+w+1] &&
          (fold[j] || !shear_ok(xyz[j],xyz[j+1],xyz[j+w],cosine)))
        return true;
    }
  return false;
}

// Each color has disjoint 3x3 neighborhoods. Replacing every incident
// four-connected path by a path through that neighborhood preserves the
// connectivity of any two retained vertices, including narrow bridges.
static __global__ void peel_boundary(uint8_t *mask, const float3 *xyz,
                                     const uint8_t *fold, int h, int w,
                                     int cy, int cx, float cosine, float min_sq, float max_sq, int *removed) {
  int stride = (w+2)/3;
  int i = blockIdx.x*blockDim.x+threadIdx.x;
  int x = (i%stride)*3+cx, y = (i/stride)*3+cy;
  if (x >= w || y >= h || !mask[y*w+x] ||
      !bad_geometry(xyz,mask,fold,h,w,y,x,cosine,min_sq,max_sq)) return;
  unsigned ring = 0;
  const int dy[] = {-1,-1,0,1,1,1,0,-1};
  const int dx[] = {0,1,1,1,0,-1,-1,-1};
  for (int j = 0; j < 8; ++j)
    if (present(mask,h,w,y+dy[j],x+dx[j])) ring |= 1u<<j;
  unsigned direct = ring & 0x55;
  if (!direct) return;
  unsigned reached = direct & -direct;
  for (int step = 0; step < 7; ++step)
    reached |= ring & ((reached << 1) | (reached >> 1) |
                      (reached << 7) | (reached >> 7));
  if ((reached & direct) == direct) {
    mask[y*w+x] = 0;
    atomicAdd(removed, 1);
  }
}

static __device__ bool pinhole_center(const uint8_t *mask, int h, int w, int y, int x) {
  return y > 0 && x > 0 && y < h-1 && x < w-1 && !mask[y*w+x] &&
         mask[y*w+x-1] && mask[y*w+x+1] && mask[(y-1)*w+x] && mask[(y+1)*w+x];
}

static __global__ void isolated_pinhole(float3 *xyz, const uint8_t *mask,
                                         uint8_t *fill, int h, int w, float cosine, float min_sq, float max_sq) {
  int i = blockIdx.x*blockDim.x+threadIdx.x;
  if (i >= h*w) return;
  fill[i] = 0;
  int y = i/w, x = i%w;
  if (!pinhole_center(mask,h,w,y,x)) return;
  // Two diagonal candidates could jointly create an unchecked quad.
  // Give the upper candidate priority so tested footprints stay independent.
  if (pinhole_center(mask,h,w,y-1,x-1) || pinhole_center(mask,h,w,y-1,x+1))
    return;
  float3 left = xyz[i-1], right = xyz[i+1], up = xyz[i-w], down = xyz[i+w];
  float3 p = make_float3((left.x+right.x+up.x+down.x)*0.25f,
                         (left.y+right.y+up.y+down.y)*0.25f,
                         (left.z+right.z+up.z+down.z)*0.25f);
  if (!spacing_ok(p,left,min_sq,max_sq) || !spacing_ok(p,right,min_sq,max_sq) ||
      !spacing_ok(p,up,min_sq,max_sq) || !spacing_ok(p,down,min_sq,max_sq)) return;
  float3 normal = area_vector(difference(right,left), difference(down,up));
  const int cells[] = {i-w-1, i-w, i-1, i};
  const int diagonal[] = {i-w-1, i-w+1, i+w-1, i+w+1};
  uint8_t quads = 0;
  for (int k = 0; k < 4; ++k) {
    if (!mask[diagonal[k]]) continue;
    int j = cells[k];
    float3 a = j == i ? p : xyz[j], b = j+1 == i ? p : xyz[j+1];
    float3 c = j+w+1 == i ? p : xyz[j+w+1], d = j+w == i ? p : xyz[j+w];
    if (!shear_ok(a,b,d,cosine) ||
        inner(area_vector(difference(b,a),difference(c,a)), normal) <= 1e-5f ||
        inner(area_vector(difference(c,a),difference(d,a)), normal) <= 1e-5f) return;
    ++quads;
  }
  if (!quads) return;
  xyz[i] = p;
  fill[i] = quads;
}

extern "C" int stitch_clean(float *xyz, uint8_t *valid, const uint8_t *fold,
                             uint8_t *pinhole, int h, int w, float cosine, float min_spacing, float max_spacing) {
  if (h < 2 || w < 2 || h > INT32_MAX/w || !(cosine > 0 && cosine < 1) || !(min_spacing > 0 && max_spacing >= min_spacing))
    return hipErrorInvalidValue;
  float min_sq = min_spacing*min_spacing, max_sq = max_spacing*max_spacing;
  int count = h*w, blocks = (count-1)/256+1;
  int color_blocks = (((h+2)/3)*((w+2)/3)-1)/256+1;
  Buffer<float> points;
  Buffer<uint8_t> mask, folds, fill;
  Buffer<int> changed;
  HIP_CHECK(points.upload(xyz, 3ull*count));
  HIP_CHECK(mask.upload(valid, count));
  HIP_CHECK(folds.upload(fold, count));
  HIP_CHECK(fill.allocate(count));
  HIP_CHECK(changed.allocate(1));
  for (int pass = 0; pass < 16; ++pass) {
    HIP_CHECK(hipMemsetAsync(changed.ptr, 0, sizeof(int)));
    for (int y = 0; y < 3; ++y)
      for (int x = 0; x < 3; ++x)
        peel_boundary<<<color_blocks,256>>>(mask.ptr,(float3 *)points.ptr,folds.ptr,h,w,y,x,cosine,min_sq,max_sq,changed.ptr);
    HIP_CHECK(hipGetLastError());
    int removed;
    HIP_CHECK(changed.download(&removed, 1));
    if (!removed) break;
  }
  isolated_pinhole<<<blocks,256>>>((float3 *)points.ptr,mask.ptr,fill.ptr,h,w,cosine,min_sq,max_sq);
  HIP_CHECK(hipGetLastError());
  HIP_CHECK(points.download(xyz, 3ull*count));
  HIP_CHECK(mask.download(valid, count));
  return fill.download(pinhole, count);
}

#include "hip_stitch_uv.inc"

#include "hip_stitch_cloud.inc"
