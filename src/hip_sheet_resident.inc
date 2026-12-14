// Included by hip_sheet_geometry.hip to share the device ridge and ARAP solvers.
struct TileDirectory {
  int3 first, shape;
  float3 volume, low, high;
  bool bounded = false;
  unsigned int *blocked_voxels = nullptr;
  int *index, *requests, *missing;
  uint8_t **slabs;
  uint8_t *availability;
};

enum { tile_w = 104, tile_h = 104, tile_d = 72,
       tile_bytes = tile_w * tile_h * tile_d, slab_tiles = 32 };

static __device__ const uint8_t *resident_tile(TileDirectory ct, float3 p, float3 &origin,
                                              uint8_t &available, bool *fault = nullptr) {
  // Samples outside the configured chart region cannot become valid front
  // vertices. In particular, dead endpoints may continue to drift there.
  if (!(p.x >= ct.low.x && p.y >= ct.low.y && p.z >= ct.low.z &&
        p.x < ct.high.x && p.y < ct.high.y && p.z < ct.high.z))
    return nullptr;
  int x = (int)(p.x / 64), y = (int)(p.y / 64), z = (int)(p.z / 32);
  int ix = x-ct.first.x, iy = y-ct.first.y, iz = z-ct.first.z;
  if (ix < 0 || iy < 0 || iz < 0 ||
      ix >= ct.shape.x || iy >= ct.shape.y || iz >= ct.shape.z) return nullptr;
  int id = (iz*ct.shape.y+iy)*ct.shape.x+ix;
  int slot = atomicAdd(ct.index+id, 0);
  if (slot < 0) {
    if (fault) *fault = true;
    if (slot == -1 && atomicCAS(ct.index+id, -1, -2) == -1)
      ct.requests[atomicAdd(ct.missing, 1)] = id;
    return nullptr;
  }
  origin = make_float3(x*64-20, y*64-20, z*32-20);
  available = ct.availability[id];
  return ct.slabs[slot/slab_tiles] + (slot%slab_tiles)*tile_bytes;
}


static __device__ bool resident_footprint(float3 p, float3 origin, uint8_t available,
                                          float search) {
  if (available != 255) {
    // An unused corner of a haloed tile can lie outside the cached CT.
    // Guard the complete tensor and interpolation footprint.
    float radius = search+4.5f;
    int x0 = (int)fmaxf(0,origin.x)/128, y0 = (int)fmaxf(0,origin.y)/128;
    int z0 = (int)fmaxf(0,origin.z)/128;
    for (int iz = (int)(p.z-radius)/128; iz <= ((int)(p.z+radius)+1)/128; ++iz)
      for (int iy = (int)(p.y-radius)/128; iy <= ((int)(p.y+radius)+1)/128; ++iy)
        for (int ix = (int)(p.x-radius)/128; ix <= ((int)(p.x+radius)+1)/128; ++ix)
          if (!(available & (1 << (4*(iz-z0)+2*(iy-y0)+ix-x0)))) {
            return false;
          }
  }
  return true;
}

static __device__ bool inside_ridge_volume(TileDirectory ct, float3 p, float search) {
  // Bounded crops have a known complete backing array. Reserve the entire
  // tensor and contrast stencil without requiring a scan-level halo.
  float border = ct.bounded ? ceilf(search + 5.5f) : 20;
  return p.x >= border && p.y >= border && p.z >= border &&
         p.x < ct.volume.x-border && p.y < ct.volume.y-border && p.z < ct.volume.z-border;
}

static __device__ void resident_ridge(TileDirectory ct, float3 p, float3 n,
                                       float search, float3 &snapped,
                                       float3 &normal, float &strength,
                                       float min_alignment = 0, bool *fault = nullptr) {
  snapped = p;
  normal = n;
  strength = 0;
  if (!inside_ridge_volume(ct,p,search))
    return;
  float3 origin;
  uint8_t available;
  const uint8_t *tile = resident_tile(ct,p,origin,available,fault);
  if (!tile) return;
  if (!resident_footprint(p,origin,available,search)) {
    strength = -1;
    return;
  }
  find_ridge(tile,tile_d,tile_h,tile_w,add(p,mul(origin,-1)),n,search,
             snapped,normal,strength,min_alignment);
  snapped = add(snapped,origin);
}

template <typename T> struct ResidentBuffer {
  T *data = nullptr;
  ~ResidentBuffer() { if (data) (void)hipFree(data); }
  hipError_t alloc(size_t count) { return hipMalloc(&data, count*sizeof(T)); }
  hipError_t upload(const T *host, size_t count) {
    return hipMemcpy(data, host, count*sizeof(T), hipMemcpyHostToDevice);
  }
  hipError_t download(T *host, size_t count) {
    return hipMemcpy(host, data, count*sizeof(T), hipMemcpyDeviceToHost);
  }
};

#define RES_TRY(call) do { hipError_t error = (call); if (error != hipSuccess) return error; } while (0)

static __global__ void publish_tiles(TileDirectory ct, const uint8_t *available,
                                     int count, int first) {
  int i = blockIdx.x*blockDim.x+threadIdx.x;
  if (i < count) {
    int id = ct.requests[i];
    ct.index[id] = first+i;
    ct.availability[id] = available[i];
  }
}

// One binomial pass per axis suppresses split peaks from voxel-scale CT noise.
template <int Axis, typename Input, typename Output>
static __global__ void filter_cube_tiles(const Input *input, Output *output, int count) {
  int i = blockIdx.x*blockDim.x+threadIdx.x;
  if (i >= count) return;
  int x = i%tile_w, y = (i/tile_w)%tile_h, z = (i/(tile_w*tile_h))%tile_d;
  int coordinate = Axis == 0 ? x : Axis == 1 ? y : z;
  int extent = Axis == 0 ? tile_w : Axis == 1 ? tile_h : tile_d;
  int stride = Axis == 0 ? 1 : Axis == 1 ? tile_w : tile_w*tile_h;
  int sum = input[i-(coordinate > 0 ? stride : 0)]+2*input[i]
      +input[i+(coordinate+1 < extent ? stride : 0)];
  output[i] = Axis == 2 ? (sum+32)/64 : sum;
}

static __device__ int cube_voxel_index(TileDirectory ct, int x, int y, int z) {
  return (z*(int)ct.volume.y+y)*(int)ct.volume.x+x;
}

static __device__ bool cube_blocked(TileDirectory ct, float3 p) {
  if (!ct.blocked_voxels) return false;
  int x = (int)roundf(p.x), y = (int)roundf(p.y), z = (int)roundf(p.z);
  if (x < 0 || x >= ct.volume.x || y < 0 || y >= ct.volume.y || z < 0 || z >= ct.volume.z)
    return true;
  int index = cube_voxel_index(ct,x,y,z);
  return ct.blocked_voxels[index/32] & (1u << (index%32));
}

static __global__ void block_cube_voxels(TileDirectory ct, const float3 *vertices, int count, float radius) {
  int i = blockIdx.x*blockDim.x+threadIdx.x;
  if (i >= count) return;
  float3 p = vertices[i];
  for (int z = max(0,(int)ceilf(p.z-radius)); z <= min((int)ct.volume.z-1,(int)floorf(p.z+radius)); ++z)
    for (int y = max(0,(int)ceilf(p.y-radius)); y <= min((int)ct.volume.y-1,(int)floorf(p.y+radius)); ++y)
      for (int x = max(0,(int)ceilf(p.x-radius)); x <= min((int)ct.volume.x-1,(int)floorf(p.x+radius)); ++x) {
        float3 delta = add(p,make_float3(-x,-y,-z));
        if (dot(delta,delta) > radius*radius) continue;
        int index = cube_voxel_index(ct,x,y,z);
        atomicOr(ct.blocked_voxels+index/32,1u << (index%32));
      }
}

struct ResidentCT {
  TileDirectory device{};
  ResidentBuffer<int> index, requests, missing;
  ResidentBuffer<uint8_t> availability, pending_availability;
  ResidentBuffer<uint8_t *> slab_directory;
  ResidentBuffer<float3> query, reference, query_points, query_normals;
  ResidentBuffer<float> query_scores;
  ResidentBuffer<const uint8_t *> query_tiles;
  int query_capacity = 0;
  std::vector<uint8_t *> slabs;
  std::vector<int> ids;
  uint8_t *staging = nullptr;
  int used = 0;
  int capacity = 0;
  sheet_load_tiles load;
  bool smooth_cube = false;
  ResidentBuffer<uint16_t> smooth_x, smooth_y;
  ResidentBuffer<unsigned int> blocked_voxels;
  ~ResidentCT() {
    for (auto slab : slabs) if (slab) (void)hipFree(slab);
    if (staging) (void)hipHostFree(staging);
  }

  hipError_t init(const int *bounds, const int *volume, sheet_load_tiles loader) {
    load = loader;
    device.volume = make_float3(volume[0], volume[1], volume[2]);
    device.low = make_float3(bounds[0], bounds[1], bounds[2]);
    device.high = make_float3(bounds[3], bounds[4], bounds[5]);
    int first[3], shape[3];
    for (int a = 0; a < 3; ++a) {
      int core = a == 2 ? 32 : 64;
      first[a] = max(0,bounds[a])/core;
      shape[a] = (min(volume[a],bounds[a+3])-1)/core-first[a]+1;
      if (shape[a] <= 0) return hipErrorInvalidValue;
    }
    device.first = make_int3(first[0], first[1], first[2]);
    device.shape = make_int3(shape[0], shape[1], shape[2]);
    size_t size = (size_t)shape[0]*shape[1]*shape[2];
    if (size > INT32_MAX) return hipErrorInvalidValue;
    capacity = (int)size;
    RES_TRY(index.alloc(size));
    RES_TRY(requests.alloc(size));
    RES_TRY(missing.alloc(1));
    RES_TRY(availability.alloc(size));
    RES_TRY(pending_availability.alloc(size));
    RES_TRY(slab_directory.alloc((size+slab_tiles-1)/slab_tiles));
    device.index = index.data;
    device.requests = requests.data;
    device.missing = missing.data;
    device.slabs = slab_directory.data;
    device.availability = availability.data;
    RES_TRY(hipMemset(index.data, 0xff, size*sizeof(int)));
    return hipMemset(missing.data, 0, sizeof(int));
  }

  hipError_t trim_for_next_chart() {
    constexpr size_t keep_budget = 768ull*1024*1024;
    if ((size_t)used*tile_bytes <= keep_budget) return hipSuccess;
    for (auto &slab : slabs) {
      RES_TRY(hipFree(slab));
      slab = nullptr;
    }
    slabs.clear();
    used = 0;
    return hipMemset(index.data, 0xff, (size_t)capacity*sizeof(int));
  }

  hipError_t reserve_queries(int count) {
    if (count <= query_capacity) return hipSuccess;
    if (query_capacity) {
      RES_TRY(hipFree(query.data)); query.data = nullptr;
      RES_TRY(hipFree(reference.data)); reference.data = nullptr;
      RES_TRY(hipFree(query_points.data)); query_points.data = nullptr;
      RES_TRY(hipFree(query_normals.data)); query_normals.data = nullptr;
      RES_TRY(hipFree(query_scores.data)); query_scores.data = nullptr;
      RES_TRY(hipFree(query_tiles.data)); query_tiles.data = nullptr;
      query_capacity = 0;
    }
    RES_TRY(query.alloc(count));
    RES_TRY(reference.alloc(count));
    RES_TRY(query_points.alloc(count));
    RES_TRY(query_normals.alloc(count));
    RES_TRY(query_scores.alloc(count));
    RES_TRY(query_tiles.alloc(count));
    query_capacity = count;
    return hipSuccess;
  }

  hipError_t service(int count) {
    if (!count) return hipSuccess;
    if (count < 0 || count > capacity-used) return hipErrorInvalidValue;
    ids.resize(count);
    std::vector<uint8_t> available(count);
    RES_TRY(requests.download(ids.data(), count));
    // Adjacent haloed tiles share native chunks. Service larger fault batches
    // in CT order so those chunks stay hot in the reader's bounded LRU.
    if (count > slab_tiles) {
      std::sort(ids.begin(),ids.end());
      RES_TRY(requests.upload(ids.data(),count));
    }
    int keys[3*slab_tiles];
    if (!staging) RES_TRY(hipHostMalloc(&staging, (size_t)slab_tiles*tile_bytes));
    int first_slot = used;
    for (int begin = 0; begin < count;) {
      int offset = used%slab_tiles;
      if (!offset) {
        uint8_t *slab;
        RES_TRY(hipMalloc(&slab, (size_t)slab_tiles*tile_bytes));
        slabs.push_back(slab);
        RES_TRY(hipMemcpy(device.slabs+used/slab_tiles, &slab,
                           sizeof(slab), hipMemcpyHostToDevice));
      }
      int n = min(count-begin, slab_tiles-offset);
      for (int i = 0; i < n; ++i) {
        int id = ids[begin+i];
        keys[3*i] = id%device.shape.x + device.first.x;
        id /= device.shape.x;
        keys[3*i+1] = id%device.shape.y + device.first.y;
        keys[3*i+2] = id/device.shape.y + device.first.z;
      }
      if (load(keys, n, staging, available.data()+begin)) return hipErrorUnknown;
      uint8_t *tiles = slabs.back()+offset*tile_bytes;
      RES_TRY(hipMemcpy(tiles,staging,(size_t)n*tile_bytes,hipMemcpyHostToDevice));
      if (smooth_cube) {
        int count = n*tile_bytes, blocks = (count-1)/256+1;
        filter_cube_tiles<0><<<blocks,256>>>(tiles,smooth_x.data,count);
        filter_cube_tiles<1><<<blocks,256>>>(smooth_x.data,smooth_y.data,count);
        filter_cube_tiles<2><<<blocks,256>>>(smooth_y.data,tiles,count);
        RES_TRY(hipGetLastError());
        RES_TRY(hipStreamSynchronize(0));
      }
      used += n;
      begin += n;
    }
    RES_TRY(pending_availability.upload(available.data(), count));
    publish_tiles<<<(count-1)/128+1,128>>>(device,pending_availability.data,count,first_slot);
    RES_TRY(hipGetLastError());
    return hipMemsetAsync(missing.data, 0, sizeof(int));
  }
};

// Single-chart w074 runs may cover the complete 38 mm claim span.  Keep this
// cap identical to Relaxer.output_width in 03_expand_and_certify.py.
static constexpr int resident_chart_width_cap = 5120;
static constexpr int resident_chart_height_cap = 2560;

extern "C" int sheet_ct_create(const int *bounds, const int *volume,
                                sheet_load_tiles load, void **handle) {
  if (!load || !handle) return hipErrorInvalidValue;
  std::unique_ptr<ResidentCT> ct(new (std::nothrow) ResidentCT);
  if (!ct) return hipErrorOutOfMemory;
  RES_TRY(ct->init(bounds,volume,load));
  *handle = ct.release();
  return hipSuccess;
}

extern "C" void sheet_ct_free(void *handle) { delete (ResidentCT *)handle; }

extern "C" int sheet_ct_set_bounded(void *handle, int smoothing) {
  if (!handle) return hipErrorInvalidValue;
  auto &ct = *(ResidentCT *)handle;
  // This mode is selected once, before completing or publishing any tile.
  if (ct.device.bounded || ct.used || ct.device.volume.x > 267 ||
      ct.device.volume.y > 267 || ct.device.volume.z > 267) return hipErrorInvalidValue;
  ct.device.bounded = true;
  ct.smooth_cube = smoothing != 0;
  if (ct.smooth_cube) {
    RES_TRY(ct.smooth_x.alloc(slab_tiles*tile_bytes));
    RES_TRY(ct.smooth_y.alloc(slab_tiles*tile_bytes));
  }
  int voxels = (int)ct.device.volume.x*(int)ct.device.volume.y*(int)ct.device.volume.z;
  int words = (voxels+31)/32;
  RES_TRY(ct.blocked_voxels.alloc(words));
  ct.device.blocked_voxels = ct.blocked_voxels.data;
  return hipMemset(ct.blocked_voxels.data,0,words*sizeof(unsigned int));
}

extern "C" int sheet_cube_block_radius(void *handle, const float *xyz, int count,
                                      float radius) {
  if (!handle || count < 1 || !(radius > 0 && radius <= 3.5f)) return hipErrorInvalidValue;
  auto &ct = *(ResidentCT *)handle;
  if (!ct.device.blocked_voxels) return hipErrorInvalidValue;
  RES_TRY(ct.reserve_queries(count));
  RES_TRY(ct.query.upload((const float3 *)xyz,count));
  block_cube_voxels<<<(count-1)/128+1,128>>>(ct.device,ct.query.data,count,radius);
  return hipGetLastError();
}

extern "C" int sheet_cube_block(void *handle, const float *xyz, int count) {
  return sheet_cube_block_radius(handle,xyz,count,3.5f);
}

extern "C" int sheet_cube_clear_blocks(void *handle) {
  if (!handle) return hipErrorInvalidValue;
  auto &ct = *(ResidentCT *)handle;
  if (!ct.device.blocked_voxels) return hipErrorInvalidValue;
  int voxels = (int)ct.device.volume.x*(int)ct.device.volume.y*(int)ct.device.volume.z;
  return hipMemset(ct.device.blocked_voxels,0,((voxels+31)/32)*sizeof(unsigned int));
}

extern "C" int sheet_ct_trim(void *handle) {
  if (!handle) return hipErrorInvalidValue;
  return ((ResidentCT *)handle)->trim_for_next_chart();
}

static __global__ void seed_query_resident(TileDirectory ct, const float3 *xyz, int count,
                                          float3 *points, float3 *normals, float *scores) {
  int i = blockIdx.x*blockDim.x+threadIdx.x;
  if (i >= count || scores[i] >= 0) return;
  bool fault = false;
  float strength;
  resident_ridge(ct,xyz[i],{},3,points[i],normals[i],strength,0,&fault);
  scores[i] = fault ? -1.f : fmaxf(0.f,strength);
}

static __global__ void localize_ridge_queries(TileDirectory ct, const float3 *xyz,
                                              int count, float search, float3 *local,
                                              const uint8_t **tiles) {
  int i = blockIdx.x*blockDim.x+threadIdx.x;
  if (i >= count) return;
  float3 p = xyz[i], origin;
  uint8_t available;
  const uint8_t *tile = nullptr;
  if (inside_ridge_volume(ct,p,search))
    tile = resident_tile(ct,p,origin,available);
  if (tile && !resident_footprint(p,origin,available,search)) tile = nullptr;
  local[i] = tile ? add(p,mul(origin,-1)) : p;
  tiles[i] = tile;
}

static __global__ void restore_ridge_world(const float3 *world, float3 *local,
                                          const uint8_t *const *tiles, int count) {
  int i = blockIdx.x*blockDim.x+threadIdx.x;
  if (i >= count || !tiles[i]) return;
  float3 p = world[i];
  float3 origin = make_float3((int)(p.x/64)*64-20,(int)(p.y/64)*64-20,(int)(p.z/32)*32-20);
  local[i] = add(local[i],origin);
}

extern "C" int sheet_ct_queries(void *handle, const float *xyz, const float *reference,
                                 int count, float search, float *points, float *normals,
                                 float *scores) {
  if (!handle || count < 1) return hipErrorInvalidValue;
  auto &ct = *(ResidentCT *)handle;
  RES_TRY(ct.reserve_queries(count));
  RES_TRY(ct.query.upload((const float3 *)xyz,count));
  if (reference) RES_TRY(ct.reference.upload((const float3 *)reference,count));
  int blocks = (count-1)/128+1, missing;
  if (reference) {
    // Use the same ridge kernel as the nonresident field. Materialize the
    // local snap before adding the origin, as the original wrapper does.
    do {
      localize_ridge_queries<<<blocks,128>>>(ct.device,ct.query.data,count,search,
                                             ct.query_points.data,ct.query_tiles.data);
      RES_TRY(hipGetLastError());
      RES_TRY(ct.missing.download(&missing,1));
      RES_TRY(ct.service(missing));
    } while (missing);
    ridge_kernel<<<blocks,128>>>(nullptr,tile_d,tile_h,tile_w,nullptr,ct.query_points.data,
        ct.reference.data,count,search,ct.query_points.data,ct.query_normals.data,
        ct.query_scores.data,ct.query_tiles.data);
    RES_TRY(hipGetLastError());
    restore_ridge_world<<<blocks,128>>>(ct.query.data,ct.query_points.data,ct.query_tiles.data,count);
    RES_TRY(hipGetLastError());
  } else {
    // The initial NaN marks unprocessed queries; a fault leaves a negative score.
    RES_TRY(hipMemsetAsync(ct.query_scores.data,0xff,count*sizeof(float)));
    do {
      seed_query_resident<<<blocks,128>>>(ct.device,ct.query.data,count,
          ct.query_points.data,ct.query_normals.data,ct.query_scores.data);
      RES_TRY(hipGetLastError());
      RES_TRY(ct.missing.download(&missing,1));
      RES_TRY(ct.service(missing));
    } while (missing);
  }
  RES_TRY(ct.query_points.download((float3 *)points,count));
  RES_TRY(ct.query_normals.download((float3 *)normals,count));
  return ct.query_scores.download(scores,count);
}

extern "C" int sheet_seed_queries(void *handle, const float *xyz, int count,
                                   float *points, float *normals, float *scores) {
  return sheet_ct_queries(handle,xyz,nullptr,count,3,points,normals,scores);
}

enum { anchor_samples = 2048 };

struct AnchorTrace {
  float3 point, normal;
  double3 tangent;
  int step, gaps;
};

static __device__ double3 direction_unit(double3 v) {
  double norm = fmax(1e-8,sqrt(v.x*v.x+v.y*v.y+v.z*v.z));
  return make_double3(v.x/norm,v.y/norm,v.z/norm);
}

static __device__ double3 direction_project(double3 v, float3 n) {
  double dot = v.x*n.x+v.y*n.y+v.z*n.z;
  return make_double3(v.x-dot*n.x,v.y-dot*n.y,v.z-dot*n.z);
}

static __global__ void init_anchors(const float3 *starts, const float3 *normals,
                                     int count, AnchorTrace *traces) {
  int i = blockIdx.x*blockDim.x+threadIdx.x;
  if (i >= 2*count) return;
  int sign = i < count ? -1 : 1;
  float3 n = normals[i%count];
  traces[i] = {starts[i%count],n,direction_unit(make_double3(-sign*n.y,sign*n.x,0)),0,0};
}

static __global__ void trace_resident(TileDirectory ct, AnchorTrace *traces, int count,
                                      float3 low, float3 high, float2 center, bool cylindrical,
                                      float3 *points, float3 *normals, uint8_t *support, int *lengths) {
  int i = blockIdx.x*blockDim.x+threadIdx.x;
  if (i >= 2*count) return;
  int sign = i < count ? -1 : 1;
  int limit = sign < 0 ? 1023 : 1024;
  AnchorTrace trace = traces[i];
  if (trace.step >= limit) return;
  while (trace.step < limit) {
    float3 point = trace.point, normal = trace.normal;
    double3 tangent = trace.tangent;
    bool hit = false, fault = false;
    // Internal midpoint samples guide the predictor through curvature while
    // keeping the exported columns on the four-voxel march.
    int substeps = cylindrical ? 2 : 1;
    double pitch = 4.0/substeps;
    for (int k = 0; k < substeps; ++k) {
      double3 v = direction_unit(direction_project(tangent,normal));
      if (cylindrical) v = direction_unit(make_double3(v.x,v.y,0));
      float3 predicted = make_float3(point.x+pitch*v.x,point.y+pitch*v.y,point.z+pitch*v.z);
      float3 measured;
      float strength;
      resident_ridge(ct,predicted,normal,1.5f,point,measured,strength,
                     cylindrical ? 0.80f : 0.75f,&fault);
      if (fault) break;
      if (cylindrical) {
        // Keep the arc in its seed cross-section. Inclined tensor normals
        // still guide the ensuing axial march.
        if (fabsf(measured.z) > 0.85f) {
          point = predicted;
          measured = normal;
          strength = 0;
        }
        point.z = predicted.z;
        normal = unit(add(mul(normal,0.65f),mul(measured,0.35f)));
      } else {
        normal = measured;
      }
      hit |= strength > 0;
      double3 azimuth = direction_unit(make_double3(-sign*normal.y,sign*normal.x,0));
      double3 transport = direction_project(v,normal);
      if (cylindrical) {
        azimuth = direction_unit(make_double3(center.y-point.y,point.x-center.x,0));
        if (azimuth.x*v.x+azimuth.y*v.y < 0)
          azimuth = make_double3(-azimuth.x,-azimuth.y,0);
        transport = direction_unit(transport);
      }
      double weight = cylindrical ? 0.5 : 0.25;
      tangent = direction_unit(make_double3(
          (1-weight)*transport.x+weight*azimuth.x,
          (1-weight)*transport.y+weight*azimuth.y,
          (1-weight)*transport.z+weight*azimuth.z));
    }
    if (fault) break;
    trace.gaps = hit ? 0 : trace.gaps+1;
    if (trace.gaps > (cylindrical ? 12 : 6) ||
        !(point.x >= low.x && point.y >= low.y && point.z >= low.z &&
          point.x < high.x && point.y < high.y && point.z < high.z)) {
      trace.step = limit;
      break;
    }
    trace.tangent = tangent;
    trace.point = point;
    trace.normal = normal;
    int column = 1023+sign*(++trace.step);
    int j = (i%count)*anchor_samples+column;
    points[j] = point;
    normals[j] = normal;
    support[j] = hit;
    if (hit) lengths[i] = trace.step;
  }
  traces[i] = trace;
}

extern "C" int sheet_trace_anchors(void *handle, const float *starts, const float *normals,
                                    int count, const float *bounds, const float *center_xy, float *points,
                                    float *directions, uint8_t *support, int *lengths) {
  if (!handle || count < 1 || count > INT32_MAX/anchor_samples) return hipErrorInvalidValue;
  auto &ct = *(ResidentCT *)handle;
  ResidentBuffer<float3> start, normal, point, direction;
  ResidentBuffer<AnchorTrace> traces;
  ResidentBuffer<uint8_t> hits;
  ResidentBuffer<int> lengths_gpu;
  size_t samples = (size_t)count*anchor_samples;
  RES_TRY(start.alloc(count));
  RES_TRY(start.upload((const float3 *)starts,count));
  RES_TRY(normal.alloc(count));
  RES_TRY(normal.upload((const float3 *)normals,count));
  RES_TRY(point.alloc(samples));
  RES_TRY(direction.alloc(samples));
  RES_TRY(hits.alloc(samples));
  RES_TRY(lengths_gpu.alloc(2*count));
  RES_TRY(traces.alloc(2*count));
  RES_TRY(hipMemsetAsync(lengths_gpu.data,0,2*count*sizeof(int)));
  RES_TRY(hipMemsetAsync(point.data,0,samples*sizeof(float3)));
  RES_TRY(hipMemsetAsync(direction.data,0,samples*sizeof(float3)));
  RES_TRY(hipMemsetAsync(hits.data,0,samples));
  int blocks = (2*count-1)/64+1;
  init_anchors<<<blocks,64>>>(start.data,normal.data,count,traces.data);
  RES_TRY(hipGetLastError());
  float3 low = make_float3(bounds[0],bounds[1],bounds[2]);
  float3 high = make_float3(bounds[3],bounds[4],bounds[5]);
  float2 center = center_xy ? make_float2(center_xy[0],center_xy[1]) : float2{};
  int missing;
  do {
    trace_resident<<<blocks,64>>>(ct.device,traces.data,count,low,high,center,center_xy != nullptr,point.data,
                                  direction.data,hits.data,lengths_gpu.data);
    RES_TRY(hipGetLastError());
    RES_TRY(ct.missing.download(&missing,1));
    RES_TRY(ct.service(missing));
  } while (missing);
  RES_TRY(point.download((float3 *)points,samples));
  RES_TRY(direction.download((float3 *)directions,samples));
  RES_TRY(hits.download(support,samples));
  return lengths_gpu.download(lengths,2*count);
}

struct ChartGrid {
  float3 *xyz, *normal;
  uint8_t *valid;
  int h, w;
};

static __device__ float3 subtract(float3 a, float3 b) {
  return add(a,mul(b,-1));
}

static __device__ float3 difference_axis(const float3 *p, int index, int count, int stride) {
  int before = max(0,index-1), after = min(count-1,index+1);
  return mul(subtract(p[after*stride],p[before*stride]), after-before == 2 ? 0.5f : 1);
}

static __device__ float3 smooth_line(const float3 *p, int i, int count, int stride,
                                     float sigma, int radius, bool reflect = false) {
  float3 sum = make_float3(0,0,0);
  float total = 0;
  for (int d = -radius; d <= radius; ++d) {
    int j = i+d;
    if (reflect) while (j < 0 || j >= count) j = j < 0 ? -j-1 : 2*count-j-1;
    j = min(max(j,0),count-1);
    float weight = expf(-0.5f*d*d/(sigma*sigma));
    sum = add(sum,mul(p[j*stride],weight));
    total += weight;
  }
  return mul(sum,1/total);
}

struct Front {
  float3 *point, *previous, *normal, *smooth, *along, *predict, *spring;
  float3 *measured, *next, *next_normal;
  float *shift, *diagonal, *correction;
  uint8_t *live, *hit, *next_live;
  int *gap;
};

enum { max_front_gap = 2, front_supported = 1, front_bridged = 2 };

struct MarchState {
  int step, left, right, hits, live, weak_steps, threshold, stopped, blocked;
};

static __global__ void align_seed(ChartGrid grid, int *signs) {
  int i = blockIdx.x*blockDim.x+threadIdx.x;
  if (i >= grid.h*grid.w || !grid.valid[i]) return;
  int y = i/grid.w, x = i%grid.w;
  float3 u = difference_axis(grid.xyz+y*grid.w,x,grid.w,1);
  float3 v = difference_axis(grid.xyz+x,y,grid.h,grid.w);
  atomicAdd(signs + (dot(cross(u,v),grid.normal[i]) < 0), 1);
}

static __global__ void orient_cube_normals(ChartGrid grid, const int *alignment) {
  int i = blockIdx.x*blockDim.x+threadIdx.x;
  if (i < grid.h*grid.w && alignment[1] > alignment[0])
    grid.normal[i] = mul(grid.normal[i],-1);
}

static __global__ void init_front(ChartGrid seed, Front row, int sign,
                                   MarchState *state, int *counts) {
  int y = blockIdx.x*blockDim.x+threadIdx.x, x = sign < 0 ? 0 : seed.w-1;
  if (y >= seed.h) return;
  int i = y*seed.w+x;
  row.point[y] = seed.xyz[i];
  row.previous[y] = seed.xyz[i-sign];
  row.normal[y] = seed.normal[i];
  row.live[y] = seed.valid[i] && seed.valid[i-sign];
  row.gap[y] = 0;
  if (seed.valid[i]) atomicAdd(counts,1);
  if (!y) {
    state->step = state->stopped = state->hits = state->blocked = 0;
    state->live = state->weak_steps = 0;
  }
}

static __global__ void front_threshold(MarchState *state, const int *count) {
  state->threshold = max(2,*count/4);
}

static __device__ bool advancing(const MarchState *state, TileDirectory ct, int budget) {
  return !state->stopped && state->step < budget && !*ct.missing;
}

static __global__ void smooth_front(Front row, int h, MarchState *state, TileDirectory ct,
                                    int budget) {
  int i = blockIdx.x*blockDim.x+threadIdx.x;
  if (i < h && advancing(state,ct,budget))
    row.smooth[i] = smooth_line(row.point,i,h,1,1.5f,6);
}

static __global__ void predict_front(Front row, int h, float length,
                                     MarchState *state, TileDirectory ct, int budget) {
  int i = blockIdx.x*blockDim.x+threadIdx.x;
  if (i >= h || !advancing(state,ct,budget)) return;
  float3 n = row.normal[i], tangent = unit(subtract(row.point[i],row.previous[i]));
  float3 v = unit(project(difference_axis(row.point,i,h,1),n));
  float3 azimuth = unit(cross(v,n));
  float orient = dot(azimuth,tangent);
  float3 transverse = unit(project(tangent,v));
  float3 direction = unit(add(mul(transverse,0.2f),mul(azimuth,0.8f*((orient>0)-(orient<0)))));
  float3 front = unit(project(difference_axis(row.smooth,i,h,1),n));
  tangent = unit(cross(front,n));
  if (dot(tangent,direction) < 0) tangent = mul(tangent,-1);
  tangent = unit(add(mul(tangent,0.55f),mul(unit(project(direction,n)),0.45f)));
  if (row.gap[i]) {
    // Hold the last supported normal and damp changes in heading while
    // extrapolating in its tangent plane.
    float3 carried = unit(project(subtract(row.point[i],row.previous[i]),n));
    tangent = unit(add(carried,mul(tangent,0.25f/(1+row.gap[i]))));
  }
  row.along[i] = front;
  row.predict[i] = add(row.point[i],mul(tangent,length));
}

static __global__ void front_springs(Front row, int h, MarchState *state, TileDirectory ct,
                                     int budget) {
  if (!advancing(state,ct,budget)) return;
  float previous = 0;
  // Thomas elimination of the regularized one-dimensional spring system.
  for (int i = 0; i < h; ++i) {
    float e = i+1 == h ? 0 : 1-dot(subtract(row.predict[i+1],row.predict[i]),
                                      unit(add(row.along[i],row.along[i+1])));
    float diagonal = i == 0 || i+1 == h ? 1.08f : 2.08f;
    float rhs = previous-e;
    if (i) {
      diagonal -= row.diagonal[i-1];
      rhs += row.shift[i-1];
    }
    row.diagonal[i] = 1/diagonal;
    row.shift[i] = rhs/diagonal;
    previous = e;
  }
  for (int i = h-2; i >= 0; --i)
    row.shift[i] += row.diagonal[i]*row.shift[i+1];
}

static __global__ void apply_front_springs(Front row, int h, MarchState *state,
                                           TileDirectory ct, int budget) {
  int i = blockIdx.x*blockDim.x+threadIdx.x;
  if (i < h && advancing(state,ct,budget))
    row.spring[i] = add(row.predict[i],mul(row.along[i],fminf(0.2f,fmaxf(-0.2f,row.shift[i]))));
}

static __device__ float3 limit_turn(float3 old, float3 n) {
  n = unit(n);
  if (dot(old,n) < 0) n = mul(n,-1);
  float angle = acosf(fminf(1,fmaxf(-1,dot(old,n))));
  float scale = fminf(1,0.348166f/fmaxf(angle,1e-7f));
  return unit(add(mul(old,1-scale),mul(n,scale)));
}

static __global__ void sample_front(Front row, int h, MarchState *state, TileDirectory ct,
                                    int budget) {
  int i = blockIdx.x*blockDim.x+threadIdx.x;
  // All rows must report their tile faults even after another row misses.
  if (i >= h || state->stopped || state->step >= budget || state->blocked) return;
  float3 p = row.spring[i], n = row.normal[i];
  if (i && i+1 < h) {
    float3 delta = subtract(smooth_line(row.spring,i,h,1,0.85f,3),p);
    p = add(p,project(project(delta,row.along[i]),n));
  }
  float3 q = p, measured = n;
  float strength = 0;
  if (row.live[i]) resident_ridge(ct,p,n,1,q,measured,strength,
                                 ct.bounded || row.gap[i] ? 0.92f : 0.8f);
  row.predict[i] = p;
  row.hit[i] = strength < 0 ? 2 : strength > 0;
  row.measured[i] = strength > 0 ? limit_turn(n,measured) : n;
  row.correction[i] = strength > 0 ? dot(subtract(q,p),measured) : 0;
}

static __device__ bool inside(float3 p, float3 low, float3 high) {
  return p.x >= low.x && p.x < high.x && p.y >= low.y && p.y < high.y
      && p.z >= low.z && p.z < high.z;
}

static __global__ void finish_front(Front row, int h, MarchState *state, TileDirectory ct,
                                    int budget, float3 low, float3 high) {
  int i = blockIdx.x*blockDim.x+threadIdx.x;
  if (i >= h || !advancing(state,ct,budget)) return;
  float correction = 0, weight = 0, total = 0;
  for (int j = -8; j <= 8; ++j) {
    int k = min(max(i+j,0),h-1);
    float w = expf(-0.125f*j*j);
    correction += w*row.correction[k];
    weight += w*(row.hit[k] == 1);
    total += w;
  }
  correction = fminf(0.45f,fmaxf(-0.45f,correction/fmaxf(weight,0.35f*total)));
  row.next[i] = row.predict[i];
  row.next_normal[i] = row.normal[i];
  bool hit = row.hit[i] == 1;
  if (hit) {
    row.next[i] = add(row.next[i],mul(row.normal[i],correction));
    row.next_normal[i] = limit_turn(row.normal[i],unit(smooth_line(row.measured,i,h,1,1.4f,6)));
  }
  bool in_roi = inside(row.next[i],low,high) && !cube_blocked(ct,row.next[i]);
  row.gap[i] = hit ? 0 : row.gap[i]+1;
  row.next_live[i] = row.live[i] && in_roi && row.gap[i] <= (ct.bounded ? 1 : max_front_gap)
      && row.hit[i] != 2;
  if (row.next_live[i]) {
    atomicAdd(&state->live,1);
    if (hit) atomicAdd(&state->hits,1);
  }
}

static __global__ void commit_front(Front row, ChartGrid expanded, int sign,
                                     int seed_start, int seed_width, MarchState *state,
                                     TileDirectory ct, int budget) {
  int y = blockIdx.x*blockDim.x+threadIdx.x;
  if (y >= expanded.h || !advancing(state,ct,budget) || state->live < state->threshold ||
      (state->hits < state->threshold && state->weak_steps >= max_front_gap))
    return;
  int x = sign < 0 ? seed_start-1-state->step : seed_start+seed_width+state->step;
  int i = y*expanded.w+x;
  expanded.xyz[i] = row.next[y];
  expanded.normal[i] = row.next_normal[y];
  expanded.valid[i] = !row.next_live[y] ? 0 :
      (row.hit[y] == 1 ? front_supported : front_bridged);
  row.previous[y] = row.point[y];
  row.point[y] = row.next[y];
  row.normal[y] = row.next_normal[y];
  row.live[y] = row.next_live[y];
}

static __global__ void advance_step(MarchState *state, TileDirectory ct, int budget, int sign) {
  if (*ct.missing) state->blocked = 1;
  if (!advancing(state,ct,budget)) return;
  if (state->live < state->threshold ||
      (state->hits < state->threshold && state->weak_steps >= max_front_gap)) {
    state->stopped = 1;
  } else {
    ++state->step;
    // Discard a trailing speculative strip unless a supported front returns.
    if (state->hits >= state->threshold) {
      state->weak_steps = 0;
      if (sign < 0) state->left = state->step;
      else state->right = state->step;
    } else {
      ++state->weak_steps;
    }
  }
  state->hits = state->live = 0;
}

static __global__ void resume_front(MarchState *state) {
  state->blocked = 0;
}

static hipError_t march_chart(ChartGrid seed, ChartGrid expanded, ResidentCT &ct,
                              int left_budget, int capacity, int steps, int spacing,
                              MarchState &result) {
  ResidentBuffer<float3> vectors;
  ResidentBuffer<float> scalars;
  ResidentBuffer<uint8_t> masks;
  ResidentBuffer<int> gap, count;
  ResidentBuffer<MarchState> state;
  int h = seed.h, blocks = (h-1)/128+1;
  RES_TRY(vectors.alloc(10ull*h));
  RES_TRY(scalars.alloc(3ull*h));
  RES_TRY(masks.alloc(3ull*h));
  RES_TRY(gap.alloc(h));
  RES_TRY(count.alloc(1));
  RES_TRY(state.alloc(1));
  RES_TRY(hipMemsetAsync(state.data,0,sizeof(MarchState)));
  float3 *v = vectors.data;
  Front row = {v,v+h,v+2*h,v+3*h,v+4*h,v+5*h,v+6*h,v+7*h,v+8*h,v+9*h,
               scalars.data,scalars.data+h,scalars.data+2*h,
               masks.data,masks.data+h,masks.data+2*h,gap.data};
  float3 low = ct.device.low, high = ct.device.high;
  for (int sign = -1; sign <= 1; sign += 2) {
    int budget = sign < 0 ? left_budget : min(steps, capacity-result.left);
    if (!budget) continue;
    RES_TRY(hipMemsetAsync(count.data,0,sizeof(int)));
    init_front<<<blocks,128>>>(seed,row,sign,state.data,count.data);
    front_threshold<<<1,1>>>(state.data,count.data);
    do {
      for (int i = 0; i < min(16,budget); ++i) {
        smooth_front<<<blocks,128>>>(row,h,state.data,ct.device,budget);
        predict_front<<<blocks,128>>>(row,h,spacing,state.data,ct.device,budget);
        front_springs<<<1,1>>>(row,h,state.data,ct.device,budget);
        apply_front_springs<<<blocks,128>>>(row,h,state.data,ct.device,budget);
        sample_front<<<blocks,128>>>(row,h,state.data,ct.device,budget);
        finish_front<<<blocks,128>>>(row,h,state.data,ct.device,budget,low,high);
        commit_front<<<blocks,128>>>(row,expanded,sign,left_budget,seed.w,state.data,ct.device,budget);
        advance_step<<<1,1>>>(state.data,ct.device,budget,sign);
      }
      RES_TRY(hipGetLastError());
      RES_TRY(state.download(&result,1));
      int missing;
      RES_TRY(ct.missing.download(&missing,1));
      RES_TRY(ct.service(missing));
      if (missing) resume_front<<<1,1>>>(state.data);
    } while (!result.stopped && result.step < budget);
  }
  return hipSuccess;
}

static __global__ void subdivide_chart(ChartGrid seed, ChartGrid grown, ChartGrid fine,
                                        int left, int start, int spacing,
                                        const int *alignment, uint8_t *bridged) {
  int i = blockIdx.x*blockDim.x+threadIdx.x;
  if (i >= fine.h*fine.w) return;
  int y = i/fine.w, column = i%fine.w;
  int x = column/spacing, remainder = column%spacing;
  int sign = alignment[1] > alignment[0] ? -1 : 1;
  float3 point[2], normal[2];
  uint8_t support[2];
  for (int k = 0; k < 2; ++k) {
    int c = x+(remainder ? k : 0)-left;
    ChartGrid src = c >= 0 && c < seed.w ? seed : grown;
    int j = y*src.w + (src.xyz == seed.xyz ? c : c+start);
    point[k] = src.xyz[j];
    normal[k] = src.normal[j];
    support[k] = src.valid[j];
  }
  float t = (float)remainder/spacing;
  fine.xyz[i] = add(point[0],mul(subtract(point[1],point[0]),t));
  fine.normal[i] = mul(unit(add(mul(normal[0],1-t),mul(normal[1],t))),sign);
  fine.valid[i] = support[0] == front_supported && support[1] == front_supported;
  bridged[i] = support[0] == front_bridged || support[1] == front_bridged;
}

static __global__ void decimate_chart(ChartGrid fine, ChartGrid coarse, int stride) {
  int i = blockIdx.x*blockDim.x+threadIdx.x;
  if (i >= coarse.h*coarse.w) return;
  int y = min((i/coarse.w)*stride,fine.h-1), x = min((i%coarse.w)*stride,fine.w-1);
  int j = y*fine.w+x;
  coarse.xyz[i] = fine.xyz[j];
  coarse.normal[i] = fine.normal[j];
  bool valid = fine.valid[j];
  for (int yy = max(0,(i/coarse.w-1)*stride); yy <= min(y+stride,fine.h-1); ++yy)
    valid &= fine.valid[yy*fine.w+x];
  for (int xx = max(0,(i%coarse.w-1)*stride); xx <= min(x+stride,fine.w-1); ++xx)
    valid &= fine.valid[y*fine.w+xx];
  // At stride one the original solver keeps every valid vertex.
  coarse.valid[i] = stride == 1 ? fine.valid[j] : valid;
}

static __global__ void masked_normals(ChartGrid chart, float3 *output) {
  int i = blockIdx.x*blockDim.x+threadIdx.x;
  if (i < chart.h*chart.w)
    output[i] = mul(chart.normal[i],chart.valid[i] != 0);
}

static __global__ void smooth_chart(const float3 *input, float3 *output, int h, int w,
                                    bool horizontal, float sigma, int radius, bool reflect) {
  int i = blockIdx.x*blockDim.x+threadIdx.x;
  if (i >= h*w) return;
  output[i] = horizontal ? smooth_line(input+(i/w)*w,i%w,w,1,sigma,radius,reflect)
                         : smooth_line(input+i%w,i/w,h,w,sigma,radius,reflect);
}

static __global__ void prepare_frames(ChartGrid coarse, const float3 *smooth,
                                      float3 *normal, bool welded) {
  int i = blockIdx.x*blockDim.x+threadIdx.x;
  if (i >= coarse.h*coarse.w || !coarse.valid[i]) return;
  float3 reference = coarse.normal[i];
  if (welded) {
    normal[i] = unit(add(reference,unit(smooth[i])));
    return;
  }
  int y = i/coarse.w, x = i%coarse.w;
  float3 u = difference_axis(smooth+y*coarse.w,x,coarse.w,1);
  float3 v = difference_axis(smooth+x,y,coarse.h,coarse.w);
  float3 n = unit(cross(u,v));
  if (dot(n,reference) < 0) n = mul(n,-1);
  normal[i] = unit(add(n,mul(reference,0.35f)));
}

static __global__ void coarse_delta(ChartGrid fine, ChartGrid coarse, int stride) {
  int i = blockIdx.x*blockDim.x+threadIdx.x;
  if (i >= coarse.h*coarse.w) return;
  int y = min((i/coarse.w)*stride,fine.h-1), x = min((i%coarse.w)*stride,fine.w-1);
  coarse.xyz[i] = subtract(coarse.xyz[i],fine.xyz[y*fine.w+x]);
}

static __global__ void sample_chart(ChartGrid chart, TileDirectory ct, float3 *offset,
                                    float3 *normal) {
  int i = blockIdx.x*blockDim.x+threadIdx.x;
  if (i >= chart.h*chart.w) return;
  float3 p = chart.xyz[i], n = chart.normal[i], q = p, measured = n;
  float strength = 0;
  if (chart.valid[i]) resident_ridge(ct,p,n,1,q,measured,strength,ct.bounded ? 0.92f : 0);
  offset[i] = make_float3(strength > 0 ? dot(subtract(q,p),n) : 0,strength > 0,0);
  normal[i] = mul(measured,chart.valid[i] != 0);
}

static __global__ void apply_chart_snap(ChartGrid chart, const float3 *offset,
                                        const float3 *normal, float gain) {
  int i = blockIdx.x*blockDim.x+threadIdx.x;
  if (i >= chart.h*chart.w || !chart.valid[i]) return;
  float3 n = chart.normal[i];
  chart.xyz[i] = add(chart.xyz[i],mul(n,gain*offset[i].x/fmaxf(offset[i].y,0.4f)));
  chart.normal[i] = unit(add(n,mul(unit(normal[i]),gain*0.25f)));
}

static hipError_t relax_resident(ChartGrid fine, ResidentCT &ct, int iterations, bool welded, float pitch, bool stiff) {
  size_t count = (size_t)fine.h*fine.w;
  int blocks = (count-1)/128+1;
  ResidentBuffer<float3> points, reference, solver, temp, smooth, normals;
  ResidentBuffer<float> scalar;
  ResidentBuffer<uint8_t> mask;
  RES_TRY(points.alloc(count));
  RES_TRY(reference.alloc(count));
  RES_TRY(normals.alloc(count));
  RES_TRY(solver.alloc(6*count));
  RES_TRY(temp.alloc(count));
  RES_TRY(smooth.alloc(count));
  RES_TRY(mask.alloc(count));
  RES_TRY(scalar.alloc(3));
  for (int stride = 8; stride >= 1; stride /= 2) {
    int h = (fine.h-2)/stride+2, w = (fine.w-2)/stride+2;
    int coarse_blocks = (h*w-1)/128+1;
    ChartGrid coarse = {points.data,reference.data,mask.data,h,w};
    for (int iter = 0; iter < (stride == 1 ? 12 : 3); ++iter) {
      decimate_chart<<<coarse_blocks,128>>>(fine,coarse,stride);
      if (welded) masked_normals<<<coarse_blocks,128>>>(coarse,normals.data);
      float3 *input = welded ? normals.data : coarse.xyz;
      float sigma = welded ? 1.5f : 2.5f;
      int radius = welded ? 6 : 10;
      smooth_chart<<<coarse_blocks,128>>>(input,temp.data,h,w,false,sigma,radius,welded);
      smooth_chart<<<coarse_blocks,128>>>(temp.data,smooth.data,h,w,true,sigma,radius,welded);
      prepare_frames<<<coarse_blocks,128>>>(coarse,smooth.data,normals.data,welded);
      RES_TRY(arap_device(coarse.xyz,normals.data,coarse.valid,h,w,stride*pitch,iterations,
                          stride == 1 ? 1.0f : 0.35f,solver.data,scalar.data));
      coarse_delta<<<coarse_blocks,128>>>(fine,coarse,stride);
      prolong_tangent<<<blocks,128>>>(fine.h,fine.w,stride,fine.normal,fine.valid,coarse.xyz,fine.xyz);
    }
    int missing;
    do {
      sample_chart<<<blocks,128>>>(fine,ct.device,points.data,reference.data);
      RES_TRY(hipGetLastError());
      RES_TRY(ct.missing.download(&missing,1));
      RES_TRY(ct.service(missing));
    } while (missing);
    float sigma = stiff ? 3.5f : 1.8f;
    int radius = stiff ? 14 : 7;
    smooth_chart<<<blocks,128>>>(points.data,temp.data,fine.h,fine.w,false,sigma,radius,true);
    smooth_chart<<<blocks,128>>>(temp.data,smooth.data,fine.h,fine.w,true,sigma,radius,true);
    smooth_chart<<<blocks,128>>>(reference.data,temp.data,fine.h,fine.w,false,sigma,radius,true);
    smooth_chart<<<blocks,128>>>(temp.data,normals.data,fine.h,fine.w,true,sigma,radius,true);
    apply_chart_snap<<<blocks,128>>>(fine,smooth.data,normals.data,stiff ? 0.5f : 1.0f);
  }
  return hipGetLastError();
}

// A local tangent seed has no privileged acquisition axis. Grow both chart
// axes with the same resident front, rotating the intermediate chart on-device.
static __device__ uint8_t cube_axis_support(ChartGrid seed, ChartGrid grown,
                                              int x, int y, int start) {
  if (x >= 0 && x < seed.w) return seed.valid[y*seed.w+x];
  return grown.valid[y*grown.w+x+start];
}

static __global__ void transpose_cube_axis(ChartGrid seed, ChartGrid grown, ChartGrid output,
                                           int left, int start, bool bridge_holes) {
  int i = blockIdx.x*blockDim.x+threadIdx.x;
  if (i >= output.h*output.w) return;
  int row = i/output.w, x = row-left, y = i%output.w;
  bool seeded = x >= 0 && x < seed.w;
  ChartGrid src = seeded ? seed : grown;
  int j = y*src.w+(seeded ? x : x+start);
  output.xyz[i] = src.xyz[j];
  output.normal[i] = src.normal[j];
  uint8_t support = src.valid[j];
  output.valid[i] = support == front_supported ||
      (bridge_holes && support == front_bridged && row > 0 && row+1 < output.h &&
       cube_axis_support(seed,grown,x-1,y,start) == front_supported &&
       cube_axis_support(seed,grown,x+1,y,start) == front_supported);
}

struct CubeChart {
  ResidentBuffer<float3> points, normals;
  ResidentBuffer<uint8_t> mask;
  ChartGrid grid;
  hipError_t alloc(int h, int w) {
    RES_TRY(points.alloc(h*w));
    RES_TRY(normals.alloc(h*w));
    RES_TRY(mask.alloc(h*w));
    grid = {points.data,normals.data,mask.data,h,w};
    return hipSuccess;
  }
};

static hipError_t expand_cube_axis(ChartGrid seed, CubeChart &output, ResidentCT &ct, int steps,
                                    bool bridge_holes) {
  CubeChart grown;
  RES_TRY(grown.alloc(seed.h,seed.w+2*steps));
  MarchState march = {};
  RES_TRY(march_chart(seed,grown.grid,ct,steps,2*steps,steps,1,march));
  RES_TRY(output.alloc(seed.w+march.left+march.right,seed.h));
  int count = output.grid.h*output.grid.w;
  transpose_cube_axis<<<(count-1)/128+1,128>>>(seed,grown.grid,output.grid,march.left,steps,bridge_holes);
  RES_TRY(hipGetLastError());
  return hipStreamSynchronize(0);
}

extern "C" int sheet_cube_chart_mode(void *handle, const float *xyz, const float *normals,
                                 const uint8_t *valid, int side, int steps, int minimum,
                                 int iterations, int bridge_holes, float *output, float *directions,
                                 uint8_t *mask, int *shape) {
  if (!handle || side < 3 || side > 9 || steps < 1 || steps > 467 ||
      minimum < side || iterations < 1) return hipErrorInvalidValue;
  auto &ct = *(ResidentCT *)handle;
  if (!ct.device.bounded) return hipErrorInvalidValue;
  shape[0] = shape[1] = 0;
  CubeChart seed, ribbon, chart;
  RES_TRY(seed.alloc(side,side));
  RES_TRY(seed.points.upload((const float3 *)xyz,side*side));
  RES_TRY(seed.normals.upload((const float3 *)normals,side*side));
  RES_TRY(seed.mask.upload(valid,side*side));
  RES_TRY(expand_cube_axis(seed.grid,ribbon,ct,steps,bridge_holes != 0));
  if (ribbon.grid.h < minimum) return hipSuccess;
  RES_TRY(expand_cube_axis(ribbon.grid,chart,ct,steps,bridge_holes != 0));
  if (chart.grid.h < minimum) return hipSuccess;
  // The UV handedness may be opposite the CT normals; orient the solver's
  // reference consistently with the chart before tangent-space relaxation.
  ResidentBuffer<int> alignment;
  RES_TRY(alignment.alloc(2));
  RES_TRY(hipMemsetAsync(alignment.data,0,2*sizeof(int)));
  int count = chart.grid.h*chart.grid.w;
  int blocks = (count-1)/128+1;
  align_seed<<<blocks,128>>>(chart.grid,alignment.data);
  orient_cube_normals<<<blocks,128>>>(chart.grid,alignment.data);
  RES_TRY(hipGetLastError());
  RES_TRY(relax_resident(chart.grid,ct,iterations,false,1,true));
  RES_TRY(chart.points.download((float3 *)output,count));
  RES_TRY(chart.normals.download((float3 *)directions,count));
  RES_TRY(chart.mask.download(mask,count));
  shape[0] = chart.grid.h;
  shape[1] = chart.grid.w;
  return hipSuccess;
}

extern "C" int sheet_cube_chart(void *handle, const float *xyz, const float *normals,
                                 const uint8_t *valid, int side, int steps, int minimum,
                                 int iterations, float *output, float *directions,
                                 uint8_t *mask, int *shape) {
  return sheet_cube_chart_mode(handle,xyz,normals,valid,side,steps,minimum,iterations,0,
                               output,directions,mask,shape);
}

extern "C" int sheet_resident_cached(void *handle, const float *xyz, const float *normals,
                                      const uint8_t *valid, int h, int w, float spacing,
                                      int steps, int iterations, int welded, int stiff, float *output,
                                      uint8_t *mask, uint8_t *bridge_mask, int *output_width) {
  if (!handle || h < 2 || (!welded && h > resident_chart_height_cap) ||
      w < 2 || w > resident_chart_width_cap || h > INT32_MAX/w ||
      (welded ? !(isfinite(spacing) && spacing > 0) : (spacing != 1 && spacing != 4)) ||
      steps < 0 || iterations < 1 || (!welded && !bridge_mask)) return hipErrorInvalidValue;
  auto &ct = *(ResidentCT *)handle;
  RES_TRY(ct.trim_for_next_chart());
  ResidentBuffer<float3> seed_xyz, seed_normal, grown_xyz, grown_normal, points, directions;
  ResidentBuffer<uint8_t> seed_mask, grown_mask, fine_mask, bridged;
  size_t count = (size_t)h*w;
  RES_TRY(seed_xyz.alloc(count));
  RES_TRY(seed_xyz.upload((const float3 *)xyz,count));
  RES_TRY(seed_normal.alloc(count));
  RES_TRY(seed_normal.upload((const float3 *)normals,count));
  RES_TRY(seed_mask.alloc(count));
  RES_TRY(seed_mask.upload(valid,count));
  ChartGrid fine = {seed_xyz.data,seed_normal.data,seed_mask.data,h,w};
  if (!welded) {
    ChartGrid seed = fine;
    const int march_pitch = static_cast<int>(spacing);
    int capacity = max(0,resident_chart_width_cap-w);
    int left = min(steps/march_pitch,capacity/2);
    int grown_width = w+left+min(capacity,steps/march_pitch);
    size_t grown_size = (size_t)h*grown_width;
    RES_TRY(grown_xyz.alloc(grown_size));
    RES_TRY(grown_normal.alloc(grown_size));
    RES_TRY(grown_mask.alloc(grown_size));
    ChartGrid grown = {grown_xyz.data,grown_normal.data,grown_mask.data,h,grown_width};
    MarchState march = {};
    RES_TRY(march_chart(seed,grown,ct,left,capacity,steps/march_pitch,march_pitch,march));
    fine.w = min(resident_chart_width_cap,(w+march.left+march.right-1)*march_pitch+1);
    count = (size_t)h*fine.w;
    if (count > INT32_MAX) return hipErrorInvalidValue;
    RES_TRY(points.alloc(count));
    RES_TRY(directions.alloc(count));
    RES_TRY(fine_mask.alloc(count));
    RES_TRY(bridged.alloc(count));
    fine.xyz = points.data;
    fine.normal = directions.data;
    fine.valid = fine_mask.data;
    ResidentBuffer<int> alignment;
    RES_TRY(alignment.alloc(2));
    RES_TRY(hipMemsetAsync(alignment.data,0,2*sizeof(int)));
    align_seed<<<(h*w-1)/128+1,128>>>(seed,alignment.data);
    subdivide_chart<<<(count-1)/128+1,128>>>(seed,grown,fine,march.left,left,march_pitch,alignment.data,bridged.data);
    RES_TRY(hipGetLastError());
    RES_TRY(hipStreamSynchronize(0));
  }
  RES_TRY(relax_resident(fine,ct,iterations,welded != 0,welded ? spacing : 1,stiff != 0));
  RES_TRY(hipMemcpy(output,fine.xyz,count*sizeof(float3),hipMemcpyDeviceToHost));
  RES_TRY(hipMemcpy(mask,fine.valid,count,hipMemcpyDeviceToHost));
  if (!welded) RES_TRY(bridged.download(bridge_mask,count));
  *output_width = fine.w;
  return hipSuccess;
}


extern "C" int sheet_resident(const float *xyz, const float *normals, const uint8_t *valid,
                               int h, int w, float spacing, int steps, int iterations, int welded,
                               const int *bounds, const int *volume, sheet_load_tiles load,
                               float *output, uint8_t *mask, uint8_t *bridge_mask, int *output_width) {
  if (!load) return hipErrorInvalidValue;
  ResidentCT ct;
  RES_TRY(ct.init(bounds,volume,load));
  return sheet_resident_cached(&ct,xyz,normals,valid,h,w,spacing,steps,iterations,welded,0,
                                output,mask,bridge_mask,output_width);
}
