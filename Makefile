HIPCC ?= /opt/rocm/bin/hipcc
HIPFLAGS ?= -O3 --offload-arch=gfx1201 -shared -fPIC
CPPFLAGS += -Iinclude
LIBS = build/libhip_sheet_geometry.so build/libhip_corridor_grid.so build/libhip_surface_sampler.so build/libhip_stitch.so
.PHONY: all clean
all: $(LIBS)
build:
	mkdir -p $@
build/libhip_sheet_geometry.so: src/hip_sheet_resident.inc src/hip_sheet_trim.inc src/hip_composite_snap.inc
build/libhip_stitch.so: src/hip_stitch_uv.inc src/hip_stitch_cloud.inc
build/libhip_%.so: src/hip_%.hip include/hip_%.h | build
	$(HIPCC) $(CPPFLAGS) $(HIPFLAGS) $< -o $@
clean:
	rm -f $(LIBS) build/libfused_branch_adam_profile6.so build/libhip_circumferential_expand.so
