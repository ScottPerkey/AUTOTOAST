// Rasterize the certified triangles on a regular UV lattice.
// A second pass rejects multiple world-space layers at the same canvas pixel.
static __device__ void uv_triangle(int id, int width, int *vertices) {
  int a = (id / 2 / (width - 1)) * width + id / 2 % (width - 1);
  vertices[0] = a;
  vertices[1] = id % 2 ? a + width + 1 : a + 1;
  vertices[2] = id % 2 ? a + width : a + width + 1;
}

static __device__ float2 uv_difference(float2 a, float2 b) {
  return make_float2(a.x - b.x, a.y - b.y);
}

static __device__ float uv_cross(float2 a, float2 b) {
  return a.x*b.y - a.y*b.x;
}

static __device__ float3 uv_point(const float3 *xyz, const float2 *uv,
                                      const int *v, float2 point) {
  float2 u = uv_difference(uv[v[1]], uv[v[0]]);
  float2 w = uv_difference(uv[v[2]], uv[v[0]]);
  float2 offset = uv_difference(point, uv[v[0]]);
  float det = uv_cross(u, w);
  float b = uv_cross(offset, w) / det, c = uv_cross(u, offset) / det;
  float3 a = xyz[v[0]], ab = difference(xyz[v[1]], a), ac = difference(xyz[v[2]], a);
  return make_float3(a.x+b*ab.x+c*ac.x, a.y+b*ab.y+c*ac.y, a.z+b*ab.z+c*ac.z);
}

static __global__ void uv_raster(const float3 *xyz, const float2 *uv,
                                      const uint8_t *mask, int sw, int triangles,
                                      int h, int w, int *owner, int *conflict,
                                      float layer_distance) {
  int id = blockIdx.x * blockDim.x + threadIdx.x;
  if (id >= triangles) return;
  int v[3];
  uv_triangle(id, sw, v);
  int a = v[0];
  if (!mask[a] || !mask[a+1] || !mask[a+sw] || !mask[a+sw+1]) return;
  float2 p = uv[v[0]], q = uv[v[1]], r = uv[v[2]];
  float2 u = uv_difference(q, p), t = uv_difference(r, p);
  float det = uv_cross(u, t);
  if (fabsf(det) < 1e-6f) return;
  int x0 = max(0, (int)ceilf(fminf(p.x, fminf(q.x,r.x)) - 1e-5f));
  int y0 = max(0, (int)ceilf(fminf(p.y, fminf(q.y,r.y)) - 1e-5f));
  int x1 = min(w-1, (int)floorf(fmaxf(p.x, fmaxf(q.x,r.x)) + 1e-5f));
  int y1 = min(h-1, (int)floorf(fmaxf(p.y, fmaxf(q.y,r.y)) + 1e-5f));
  for (int y = y0; y <= y1; ++y) {
    for (int x = x0; x <= x1; ++x) {
      float2 point = make_float2(x,y), offset = uv_difference(point,p);
      float b = uv_cross(offset,t)/det, c = uv_cross(u,offset)/det;
      if (b < -1e-5f || c < -1e-5f || b+c > 1.f+1e-5f) continue;
      int pixel = y*w+x;
      if (!conflict) {
        atomicMin(owner + pixel, id);
      } else if (owner[pixel] != id) {
        int other[3];
        uv_triangle(owner[pixel], sw, other);
        float3 delta = difference(uv_point(xyz,uv,v,point), uv_point(xyz,uv,other,point));
        if (inner(delta,delta) > layer_distance*layer_distance) atomicOr(conflict + pixel, 1);
      }
    }
  }
}

static __global__ void uv_resolve(const float3 *source, const float2 *uv,
                                       int sw, int h, int w, const int *owner,
                                       const int *conflict, float3 *xyz, float3 *normals, uint8_t *status) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= h*w) return;
  xyz[i] = make_float3(0,0,0);
  normals[i] = make_float3(0,0,0);
  status[i] = conflict[i] ? 2 : owner[i] < 0x7f7f7f7f;
  if (status[i] != 1) return;
  int v[3];
  uv_triangle(owner[i], sw, v);
  float3 normal = area_vector(difference(source[v[1]],source[v[0]]),
                              difference(source[v[2]],source[v[0]]));
  float scale = rsqrtf(fmaxf(inner(normal,normal),1e-16f));
  normals[i] = make_float3(normal.x*scale,normal.y*scale,normal.z*scale);
  xyz[i] = uv_point(source, uv, v, make_float2(i%w,i/w));
}

extern "C" int stitch_uv_raster(const float *xyz, const float *uv, const uint8_t *mask,
                                     int sh, int sw, int h, int w, float layer_distance,
                                     float *result, float *normals, uint8_t *status) {
  if (sh < 2 || sw < 2 || sh > 0x7f7f7f7f/2/sw ||
      h <= 0 || w <= 0 || h > INT32_MAX/w || layer_distance <= 0)
    return hipErrorInvalidValue;
  const int triangles = 2*(sh-1)*(sw-1), count = h*w;
  Buffer<float3> points, output, directions;
  Buffer<float2> projected;
  Buffer<uint8_t> valid, flags;
  Buffer<int> owner, conflict;
  HIP_CHECK(points.upload((const float3 *)xyz, (size_t)sh*sw));
  HIP_CHECK(projected.upload((const float2 *)uv, (size_t)sh*sw));
  HIP_CHECK(valid.upload(mask, (size_t)sh*sw));
  HIP_CHECK(owner.allocate(count));
  HIP_CHECK(conflict.allocate(count));
  HIP_CHECK(output.allocate(count));
  HIP_CHECK(directions.allocate(count));
  HIP_CHECK(flags.allocate(count));
  HIP_CHECK(hipMemsetAsync(owner.ptr, 0x7f, (size_t)count*sizeof(int)));
  HIP_CHECK(hipMemsetAsync(conflict.ptr, 0, (size_t)count*sizeof(int)));
  uv_raster<<<(triangles-1)/256+1,256>>>(points.ptr, projected.ptr, valid.ptr,
                                         sw, triangles, h, w, owner.ptr, nullptr, layer_distance);
  HIP_CHECK(hipGetLastError());
  uv_raster<<<(triangles-1)/256+1,256>>>(points.ptr, projected.ptr, valid.ptr,
                                         sw, triangles, h, w, owner.ptr, conflict.ptr, layer_distance);
  HIP_CHECK(hipGetLastError());
  uv_resolve<<<(count-1)/256+1,256>>>(points.ptr, projected.ptr, sw, h, w, owner.ptr,
                                       conflict.ptr, output.ptr, directions.ptr, flags.ptr);
  HIP_CHECK(hipGetLastError());
  HIP_CHECK(output.download((float3 *)result, count));
  HIP_CHECK(directions.download((float3 *)normals, count));
  return flags.download(status, count);
}
