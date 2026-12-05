// GPU spacing, shear and orientation tests for the boundary peel in Stage 3.
struct TrimCell {
  float3 cross, first, second;
  float lu, lv, cosine;
  uint8_t bad_u, bad_v, pinched;
};

struct TrimChart {
  int h, w;
  ResidentBuffer<TrimCell> geometry;
  ResidentBuffer<float3> vectors, blurred;
  ResidentBuffer<uint8_t> mask, next, bad_cells;
  ResidentBuffer<int> changed;
};

static __global__ void trim_geometry(const float3 *xyz, TrimCell *cells, int h, int w,
                                     float min_spacing, float max_spacing, float max_cosine) {
  int i = blockIdx.x*blockDim.x+threadIdx.x;
  if (i >= h*w) return;
  int x = i%w, y = i/w;
  float3 u{}, v{};
  if (x+1 < w) u = subtract(xyz[i+1],xyz[i]);
  if (y+1 < h) v = subtract(xyz[i+w],xyz[i]);
  float lu = sqrtf(dot(u,u)), lv = sqrtf(dot(v,v));
  TrimCell cell{};
  cell.lu = lu;
  cell.lv = lv;
  cell.bad_u = x+1 < w && (lu < min_spacing || lu > max_spacing);
  cell.bad_v = y+1 < h && (lv < min_spacing || lv > max_spacing);
  if (x+1 < w && y+1 < h) {
    float3 diagonal = subtract(xyz[i+w+1],xyz[i]);
    cell.cross = cross(u,v);
    cell.first = cross(u,diagonal);
    cell.second = cross(diagonal,v);
    cell.cosine = fabsf(dot(u,v)/fmaxf(lu*lv,1e-8f));
    cell.pinched = cell.cosine > max_cosine;
  }
  cells[i] = cell;
}

static __device__ bool trim_quad(const uint8_t *mask, int i, int w) {
  return mask[i] && mask[i+1] && mask[i+w] && mask[i+w+1];
}
static __global__ void trim_reference(const TrimCell *cells, const uint8_t *mask,
                                      float3 *reference, int h, int w, bool masked) {
  int i = blockIdx.x*blockDim.x+threadIdx.x;
  int x = i%(w-1), y = i/(w-1), vertex = y*w+x;
  if (y < h-1)
    reference[i] = (!masked || trim_quad(mask,vertex,w)) ? cells[vertex].cross : float3{};
}

static __global__ void trim_quads(const TrimCell *cells, const uint8_t *mask,
                                  const float3 *reference, uint8_t *bad, int h, int w, bool orientation_only) {
  int i = blockIdx.x*blockDim.x+threadIdx.x;
  int x = i%(w-1), y = i/(w-1), vertex = y*w+x;
  if (y >= h-1) return;
  TrimCell cell = cells[vertex];
  float3 normal = unit(reference[i]);
  bad[i] = trim_quad(mask,vertex,w) && ((!orientation_only && cell.pinched) ||
            fminf(dot(cell.first,normal),dot(cell.second,normal)) <= 1e-6f);
}

static __global__ void trim_vertices(const TrimCell *cells, const uint8_t *mask,
                                     const uint8_t *bad, uint8_t *next, int h, int w,
                                     int *changed, bool violations) {
  int i = blockIdx.x*blockDim.x+threadIdx.x;
  if (i >= h*w) return;
  int x = i%w, y = i/w;
  bool remove = false;
  if (mask[i]) {
    remove = (x && mask[i-1] && cells[i-1].bad_u)
          || (x+1 < w && mask[i+1] && cells[i].bad_u)
          || (y && mask[i-w] && cells[i-w].bad_v)
          || (y+1 < h && mask[i+w] && cells[i].bad_v);
    for (int yy = max(0,y-1); yy <= min(y,h-2); ++yy)
      for (int xx = max(0,x-1); xx <= min(x,w-2); ++xx)
        remove |= bad[yy*(w-1)+xx] != 0;
    if (remove && !violations) atomicExch(changed,1);
  }
  next[i] = violations ? remove : mask[i] && !remove;
}

static hipError_t init_trim(const float *xyz, int h, int w, float min_spacing,
                               float max_spacing, float max_cosine, void **handle) {
  if (!handle || h < 2 || w < 2 || h > INT32_MAX/w) return hipErrorInvalidValue;
  std::unique_ptr<TrimChart> chart(new (std::nothrow) TrimChart);
  if (!chart) return hipErrorOutOfMemory;
  chart->h = h;
  chart->w = w;
  int count = h*w, quads = (h-1)*(w-1);
  ResidentBuffer<float3> points;
  RES_TRY(points.alloc(count));
  RES_TRY(points.upload((const float3 *)xyz,count));
  RES_TRY(chart->geometry.alloc(count));
  RES_TRY(chart->vectors.alloc(quads));
  RES_TRY(chart->blurred.alloc(quads));
  RES_TRY(chart->bad_cells.alloc(quads));
  RES_TRY(chart->mask.alloc(count));
  RES_TRY(chart->next.alloc(count));
  RES_TRY(chart->changed.alloc(1));
  trim_geometry<<<(count-1)/128+1,128>>>(points.data,chart->geometry.data,h,w,
                                           min_spacing,max_spacing,max_cosine);
  RES_TRY(hipGetLastError());
  RES_TRY(hipStreamSynchronize(0));
  *handle = chart.release();
  return hipSuccess;
}

extern "C" int sheet_trim_create(const float *xyz, int h, int w, void **handle) {
  return init_trim(xyz,h,w,0.45f,1.85f,0.34f,handle);
}

static hipError_t blur_trim_reference(TrimChart &chart, const uint8_t *mask, bool masked) {
  int h = chart.h, w = chart.w, blocks = ((h-1)*(w-1)-1)/128+1;
  RES_TRY(chart.mask.upload(mask,h*w));
  trim_reference<<<blocks,128>>>(chart.geometry.data,chart.mask.data,chart.vectors.data,h,w,masked);
  smooth_chart<<<blocks,128>>>(chart.vectors.data,chart.blurred.data,h-1,w-1,false,2,8,true);
  smooth_chart<<<blocks,128>>>(chart.blurred.data,chart.vectors.data,h-1,w-1,true,2,8,true);
  return hipGetLastError();
}

extern "C" int sheet_trim_pass(void *handle, uint8_t *mask, int *changed) {
  auto &chart = *(TrimChart *)handle;
  int h = chart.h, w = chart.w, count = h*w, blocks = ((h-1)*(w-1)-1)/128+1;
  RES_TRY(blur_trim_reference(chart,mask,true));
  RES_TRY(hipMemsetAsync(chart.changed.data,0,sizeof(int)));
  trim_quads<<<blocks,128>>>(chart.geometry.data,chart.mask.data,chart.vectors.data,
                            chart.bad_cells.data,h,w,false);
  trim_vertices<<<(count-1)/128+1,128>>>(chart.geometry.data,chart.mask.data,chart.bad_cells.data,
                                         chart.next.data,h,w,chart.changed.data,false);
  RES_TRY(hipGetLastError());
  RES_TRY(chart.changed.download(changed,1));
  return *changed ? chart.next.download(mask,count) : hipSuccess;
}

extern "C" void sheet_trim_free(void *handle) { delete (TrimChart *)handle; }

extern "C" int sheet_chart_violations(const float *xyz, const uint8_t *mask, int h, int w,
                                      float min_spacing, float max_spacing, float max_cosine,
                                      int orientation_only, uint8_t *output) {
  void *handle;
  RES_TRY(init_trim(xyz,h,w,min_spacing,max_spacing,max_cosine,&handle));
  std::unique_ptr<TrimChart> chart((TrimChart *)handle);
  RES_TRY(blur_trim_reference(*chart,mask,true));
  int blocks = ((h-1)*(w-1)-1)/128+1;
  trim_quads<<<blocks,128>>>(chart->geometry.data,chart->mask.data,chart->vectors.data,
                             chart->bad_cells.data,h,w,orientation_only != 0);
  RES_TRY(hipGetLastError());
  if (orientation_only)
    return hipMemcpy2D(output,w,chart->bad_cells.data,w-1,w-1,h-1,hipMemcpyDeviceToHost);
  trim_vertices<<<(h*w-1)/128+1,128>>>(chart->geometry.data,chart->mask.data,chart->bad_cells.data,
                                       chart->next.data,h,w,nullptr,true);
  RES_TRY(hipGetLastError());
  return chart->next.download(output,(size_t)h*w);
}

static __host__ __device__ sheet_geometry_metrics combine_metrics(sheet_geometry_metrics a,
                                                           sheet_geometry_metrics b) {
  return {a.vertices+b.vertices,a.edges+b.edges,a.quads+b.quads,
          a.bad_spacing+b.bad_spacing,a.bad_jacobian+b.bad_jacobian,
          fminf(a.min_spacing,b.min_spacing),fmaxf(a.max_spacing,b.max_spacing),
          fminf(a.min_area,b.min_area),fmaxf(a.max_cosine,b.max_cosine)};
}

static __global__ void reduce_metrics(const TrimCell *cells, const uint8_t *mask,
                                      const float3 *reference, int h, int w,
                                      sheet_geometry_metrics *output) {
  __shared__ sheet_geometry_metrics scratch[128];
  int lane = threadIdx.x, i = blockIdx.x*blockDim.x+lane;
  sheet_geometry_metrics result{0,0,0,0,0,INFINITY,0,INFINITY,0};
  if (i < h*w && mask[i]) {
    result.vertices = 1;
    int x = i%w, y = i/w;
    TrimCell cell = cells[i];
    if (x+1 < w && mask[i+1]) {
      ++result.edges;
      result.bad_spacing += cell.bad_u;
      result.min_spacing = result.max_spacing = cell.lu;
    }
    if (y+1 < h && mask[i+w]) {
      ++result.edges;
      result.bad_spacing += cell.bad_v;
      result.min_spacing = fminf(result.min_spacing,cell.lv);
      result.max_spacing = fmaxf(result.max_spacing,cell.lv);
    }
    if (x+1 < w && y+1 < h && trim_quad(mask,i,w)) {
      float3 n = unit(reference[y*(w-1)+x]);
      result.quads = 1;
      result.bad_jacobian = fminf(dot(cell.first,n),dot(cell.second,n)) <= 1e-6f;
      result.min_area = sqrtf(dot(cell.cross,cell.cross));
      result.max_cosine = cell.cosine;
    }
  }
  scratch[lane] = result;
  __syncthreads();
  for (int stride = 64; stride; stride /= 2) {
    if (lane < stride) scratch[lane] = combine_metrics(scratch[lane],scratch[lane+stride]);
    __syncthreads();
  }
  if (!lane) output[blockIdx.x] = scratch[0];
}

extern "C" int sheet_chart_metrics(const float *xyz, const uint8_t *mask, int h, int w,
                                   float min_spacing, float max_spacing, int masked,
                                   sheet_geometry_metrics *output) {
  void *handle;
  RES_TRY(init_trim(xyz,h,w,min_spacing,max_spacing,1,&handle));
  std::unique_ptr<TrimChart> chart((TrimChart *)handle);
  RES_TRY(blur_trim_reference(*chart,mask,masked != 0));
  int blocks = (h*w-1)/128+1;
  ResidentBuffer<sheet_geometry_metrics> reductions;
  RES_TRY(reductions.alloc(blocks));
  reduce_metrics<<<blocks,128>>>(chart->geometry.data,chart->mask.data,chart->vectors.data,
                                 h,w,reductions.data);
  RES_TRY(hipGetLastError());
  std::unique_ptr<sheet_geometry_metrics[]> host(new (std::nothrow) sheet_geometry_metrics[blocks]);
  if (!host) return hipErrorOutOfMemory;
  RES_TRY(reductions.download(host.get(),blocks));
  *output = host[0];
  for (int i = 1; i < blocks; ++i) *output = combine_metrics(*output,host[i]);
  return hipSuccess;
}
