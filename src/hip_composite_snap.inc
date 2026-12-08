// Profile ridge projection for the assembled UV chart.
static __device__ bool composite_sample(const uint8_t *tile, TileDirectory ct,
                                         float3 p, float3 origin, uint8_t available,
                                         float &value) {
  int x = (int)floorf(p.x), y = (int)floorf(p.y), z = (int)floorf(p.z);
  if (x < 0 || x+1 >= tile_w || y < 0 || y+1 >= tile_h || z < 0 || z+1 >= tile_d)
    return false;
  int wx = x+(int)origin.x, wy = y+(int)origin.y, wz = z+(int)origin.z;
  if (wx < 0 || wy < 0 || wz < 0 || wx+1 >= ct.volume.x ||
      wy+1 >= ct.volume.y || wz+1 >= ct.volume.z) return false;
  if (available != 255) {
    int ox = max(0,(int)origin.x)/128, oy = max(0,(int)origin.y)/128;
    int oz = max(0,(int)origin.z)/128;
    for (int dz = 0; dz < 2; ++dz)
      for (int dy = 0; dy < 2; ++dy)
        for (int dx = 0; dx < 2; ++dx) {
          int bit = (wx+dx)/128-ox+2*((wy+dy)/128-oy)+4*((wz+dz)/128-oz);
          if (!(available & (1 << min(7,max(0,bit))))) return false;
        }
  }
  double fx = p.x-x, fy = p.y-y, fz = p.z-z, sampled = 0;
  for (int dz = 0; dz < 2; ++dz)
    for (int dy = 0; dy < 2; ++dy)
      for (int dx = 0; dx < 2; ++dx) {
        double weight = (dx ? fx : 1-fx)*(dy ? fy : 1-fy)*(dz ? fz : 1-fz);
        sampled += tile[((z+dz)*tile_h+y+dy)*tile_w+x+dx]*weight;
      }
  value = (float)sampled;
  return true;
}

static __device__ float3 profile_offset(float3 point, float3 normal, float offset) {
  return {__fadd_rn(point.x,__fmul_rn(offset,normal.x)),
          __fadd_rn(point.y,__fmul_rn(offset,normal.y)),
          __fadd_rn(point.z,__fmul_rn(offset,normal.z))};
}

static __global__ void composite_profiles(TileDirectory ct, const float3 *xyz,
                                          const float3 *normal, const uint8_t *flags,
                                          int count, int steps, float *shifts) {
  int i = blockIdx.x*blockDim.x+threadIdx.x;
  if (i >= count || !flags[i] || !isinf(shifts[i])) return;
  float3 p = xyz[i], n = normal[i], origin;
  uint8_t available;
  bool fault = false;
  const uint8_t *tile = resident_tile(ct,p,origin,available,&fault);
  if (fault) return;
  float best = -INFINITY, shift = NAN;
  if (tile) {
    p = subtract(p,origin);
    const float offsets[] = {0,-0.65f,0.65f,-4,4};
    const float weights[] = {0.5f,0.25f,0.25f,-0.5f,-0.5f};
    float left = 0, center = 0;
    bool left_ok = false, center_ok = false;
    for (int k = -steps-1; k <= steps+1; ++k) {
      float3 q = profile_offset(p,n,0.5f*k);
      float right = 0;
      bool right_ok = true;
      for (int j = 0; j < 5; ++j) {
        float value = 0;
        right_ok &= composite_sample(tile,ct,profile_offset(q,n,offsets[j]),origin,available,value);
        right = __fadd_rn(right,__fmul_rn(weights[j],value));
      }
      float curvature = (2*center-left)-right, offset = 0.5f*(k-1);
      if (left_ok && center_ok && right_ok && (flags[i] >= 2 || fabsf(offset) <= 0.5f) &&
          center >= 2 && center >= left && center >= right && curvature >= 0.12f) {
        // Mode 3 is the sheet centerline lock: rank CT ridge strength across
        // the full band without the legacy near-zero displacement prior.
        float score = flags[i] >= 3 ? center : center-1.5f*(offset*offset);
        if (score > best) {
          best = score;
          shift = fminf(0.5f*steps,fmaxf(-0.5f*steps,offset+0.25f*(right-left)/curvature));
        }
      }
      left = center;
      left_ok = center_ok;
      center = right;
      center_ok = right_ok;
    }
  }
  shifts[i] = shift;
}

static __global__ void init_profile_shifts(float *shifts, int count) {
  int i = blockIdx.x*blockDim.x+threadIdx.x;
  if (i < count) shifts[i] = INFINITY;
}

extern "C" int sheet_composite_shifts(void *handle, const float *xyz, const float *normal,
                                       const uint8_t *flags, int count, int steps, float *shifts) {
  if (!handle || count < 1 || steps < 1) return hipErrorInvalidValue;
  auto &ct = *(ResidentCT *)handle;
  ResidentBuffer<uint8_t> active;
  RES_TRY(ct.reserve_queries(count));
  RES_TRY(ct.query.upload((const float3 *)xyz,count));
  RES_TRY(ct.reference.upload((const float3 *)normal,count));
  RES_TRY(active.alloc(count));
  RES_TRY(active.upload(flags,count));
  int blocks = (count-1)/128+1, missing;
  init_profile_shifts<<<blocks,128>>>(ct.query_scores.data,count);
  do {
    composite_profiles<<<blocks,128>>>(ct.device,ct.query.data,ct.reference.data,active.data,
                                       count,steps,ct.query_scores.data);
    RES_TRY(hipGetLastError());
    RES_TRY(ct.missing.download(&missing,1));
    RES_TRY(ct.service(missing));
  } while (missing);
  return ct.query_scores.download(shifts,count);
}
