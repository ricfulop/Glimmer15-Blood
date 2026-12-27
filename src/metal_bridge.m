// Owned Metal bridge. Derived in part from blood-metal (MIT); see THIRD_PARTY.md.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <ImageIO/ImageIO.h>
#import <CoreGraphics/CoreGraphics.h>
#include <fcntl.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include "metal_bridge.h"

static uint64_t bc_metal4_active = 0;

static bool bc_supports_metal4_nax(id<MTLDevice> d) {
#if defined(__MAC_26_0)
    if (@available(macOS 26.0, *)) {
        const char *dis = getenv("GLIMMER_DISABLE_METAL4");
        if (dis && dis[0] != '\0' && dis[0] != '0') return false;
        return [d supportsFamily:MTLGPUFamilyApple10];
    }
#endif
    (void)d;
    return false;
}

static const char bc_msl[] = {
#embed "kernels/common.metal"
    ,
#embed "kernels/iq_tables.metal"
    ,
#embed "kernels/matmul_pre.metal"
    ,
#embed "kernels/matmul_dec.metal"
    ,
#embed "kernels/attn_prefix.metal"
    ,
#embed "kernels/attn_tail.metal"
    ,
#embed "kernels/ops.metal"
    ,
#embed "kernels/vision.metal"
    ,
#embed "kernels/dflash.metal"
    , 0};

static _Thread_local char bc_err[2048];
static int32_t bc_fail(const char *msg) { strlcpy(bc_err, msg ? msg : "unknown error", sizeof bc_err); return -1; }
static int32_t bc_fail_ns(NSError *e, const char *fb) { return bc_fail(e ? e.localizedDescription.UTF8String : fb); }
static uint64_t bc_keep(id o) { return (uint64_t)(uintptr_t)(__bridge_retained void *)o; }
#define BC_OBJ(T, h) ((__bridge T)(void *)(uintptr_t)(h))

uint64_t bc_last_error(uint8_t *buf, size_t len) {
    size_t n = strlen(bc_err);
    memcpy(buf, bc_err, n < len ? n : len);
    return n < len ? n : len;
}
int32_t bc_device_open(uint64_t *out_dev, uint64_t *out_queue) {
    @autoreleasepool {
        id<MTLDevice> d = MTLCreateSystemDefaultDevice();
        if (!d) return bc_fail("no Metal device");
        id<MTLCommandQueue> q = [d newCommandQueue];
        if (!q) return bc_fail("no command queue");
        *out_dev = bc_keep(d); *out_queue = bc_keep(q);
        return 0;
    }
}
uint64_t bc_device_info(uint64_t dev, uint32_t what) {
    id<MTLDevice> d = BC_OBJ(id<MTLDevice>, dev);
    switch (what) {
        case 0: return d.maxBufferLength;
        case 1: return d.recommendedMaxWorkingSetSize;
        case 2: return d.currentAllocatedSize;
        case 3: return [d supportsFamily:MTLGPUFamilyApple9];
        case 4: return bc_supports_metal4_nax(d) ? 1ULL : 0ULL;
        case 5: return (uint64_t)getpagesize();
        case 6: return bc_metal4_active;
        default: return 0;
    }
}
int32_t bc_map_file(uint64_t dev, const uint8_t *path, size_t path_len, uint64_t *out_buf, uint64_t *out_file_len) {
    @autoreleasepool {
        char p[4096];
        if (path_len >= sizeof p) return bc_fail("path too long");
        memcpy(p, path, path_len); p[path_len] = 0;
        int fd = open(p, O_RDONLY | O_CLOEXEC);
        if (fd < 0) return bc_fail(strerror(errno));
        struct stat st;
        if (fstat(fd, &st) != 0 || st.st_size <= 0) { close(fd); return bc_fail("cannot stat model file"); }
        size_t page = (size_t)getpagesize();
        size_t map_len = ((size_t)st.st_size + page - 1) & ~(page - 1);
        void *m = mmap(NULL, map_len, PROT_READ, MAP_SHARED, fd, 0);
        close(fd);
        if (m == MAP_FAILED) return bc_fail(strerror(errno));
        id<MTLBuffer> b = [BC_OBJ(id<MTLDevice>, dev) newBufferWithBytesNoCopy:m length:map_len
            options:MTLResourceStorageModeShared
            deallocator:^(void *ptr, NSUInteger len) { munmap(ptr, len); }];
        if (!b) { munmap(m, map_len); return bc_fail("newBufferWithBytesNoCopy failed"); }
        *out_buf = bc_keep(b); *out_file_len = (uint64_t)st.st_size;
        return 0;
    }
}
int32_t bc_buffer_new(uint64_t dev, uint64_t len, uint64_t *out_buf) {
    @autoreleasepool {
        id<MTLBuffer> b = [BC_OBJ(id<MTLDevice>, dev) newBufferWithLength:len options:MTLResourceStorageModeShared];
        if (!b) return bc_fail("newBufferWithLength failed");
        *out_buf = bc_keep(b);
        return 0;
    }
}
int32_t bc_buffer_write(uint64_t buf, uint64_t off, const uint8_t *src, size_t len) {
    @autoreleasepool {
        id<MTLBuffer> b = BC_OBJ(id<MTLBuffer>, buf);
        if (off > b.length || len > b.length - off) return bc_fail("buffer write out of range");
        memcpy((uint8_t *)b.contents + off, src, len);
        return 0;
    }
}
int32_t bc_buffer_read(uint64_t buf, uint64_t off, uint8_t *dst, size_t len) {
    @autoreleasepool {
        id<MTLBuffer> b = BC_OBJ(id<MTLBuffer>, buf);
        if (off > b.length || len > b.length - off) return bc_fail("buffer read out of range");
        memcpy(dst, (const uint8_t *)b.contents + off, len);
        return 0;
    }
}
int32_t bc_library_new(uint64_t dev, uint64_t *out_lib) {
    @autoreleasepool {
        id<MTLDevice> d = BC_OBJ(id<MTLDevice>, dev);
        NSError *e = nil;
        id<MTLLibrary> l = nil;
        bc_metal4_active = 0;
#if defined(__MAC_26_0)
        if (bc_supports_metal4_nax(d)) {
            if (@available(macOS 26.0, *)) {
                MTLCompileOptions *o4 = [MTLCompileOptions new];
                o4.languageVersion = MTLLanguageVersion4_0;
                o4.preprocessorMacros = @{ @"GLIMMER_METAL4_NAX": @1 };
                l = [d newLibraryWithSource:@(bc_msl) options:o4 error:&e];
                if (l) {
                    bc_metal4_active = 1;
                    *out_lib = bc_keep(l);
                    return 0;
                }
                // Automatic graceful fallback to Metal 3.2 if Metal 4 compile fails on a future OS/driver.
                e = nil;
            }
        }
#endif
        MTLCompileOptions *o = [MTLCompileOptions new];
        o.languageVersion = MTLLanguageVersion3_2;
        l = [d newLibraryWithSource:@(bc_msl) options:o error:&e];
        if (!l) return bc_fail_ns(e, "shader compile failed");
        *out_lib = bc_keep(l);
        return 0;
    }
}
int32_t bc_pipeline_new(uint64_t dev, uint64_t lib, const uint8_t *name, size_t name_len,
                        const uint32_t *consts, size_t n_consts, uint64_t *out_pipe) {
    @autoreleasepool {
        NSError *e = nil;
        NSString *s = [[NSString alloc] initWithBytes:name length:name_len encoding:NSUTF8StringEncoding];
        MTLFunctionConstantValues *v = [MTLFunctionConstantValues new];
        for (size_t i = 0; i < n_consts; i++) [v setConstantValue:&consts[i] type:MTLDataTypeUInt atIndex:i];
        id<MTLFunction> f = [BC_OBJ(id<MTLLibrary>, lib) newFunctionWithName:s constantValues:v error:&e];
        if (!f) return bc_fail_ns(e, "kernel not found");
        id<MTLComputePipelineState> p = [BC_OBJ(id<MTLDevice>, dev) newComputePipelineStateWithFunction:f error:&e];
        if (!p) return bc_fail_ns(e, "pipeline failed");
        *out_pipe = bc_keep(p);
        return 0;
    }
}
uint64_t bc_pipeline_info(uint64_t pipe, uint32_t what) {
    id<MTLComputePipelineState> p = BC_OBJ(id<MTLComputePipelineState>, pipe);
    return what == 0 ? p.maxTotalThreadsPerThreadgroup : what == 1 ? p.threadExecutionWidth : p.staticThreadgroupMemoryLength;
}
int32_t bc_residency_new(uint64_t dev, uint64_t queue, const uint64_t *bufs, size_t n, uint64_t *out_set) {
    @autoreleasepool {
        NSError *e = nil;
        MTLResidencySetDescriptor *d = [MTLResidencySetDescriptor new];
        d.initialCapacity = n;
        id<MTLResidencySet> s = [BC_OBJ(id<MTLDevice>, dev) newResidencySetWithDescriptor:d error:&e];
        if (!s) return bc_fail_ns(e, "residency set failed");
        for (size_t i = 0; i < n; i++) [s addAllocation:BC_OBJ(id<MTLBuffer>, bufs[i])];
        [s commit];
        [s requestResidency];
        [BC_OBJ(id<MTLCommandQueue>, queue) addResidencySet:s];
        *out_set = bc_keep(s);
        return 0;
    }
}
void bc_residency_remove(uint64_t queue, uint64_t set) {
    if (!set) return;
    @autoreleasepool {
        id<MTLResidencySet> s = (__bridge_transfer id<MTLResidencySet>)(void *)(uintptr_t)set;
        if (queue) [BC_OBJ(id<MTLCommandQueue>, queue) removeResidencySet:s];
        [s endResidency];
        [s removeAllAllocations];
        [s commit];
    }
}
int32_t bc_decode_image_rgb(const uint8_t *data, size_t data_len, uint32_t *out_w, uint32_t *out_h,
                            uint8_t *out_rgb, size_t max_rgb_len, uint64_t *out_rgb_len) {
    @autoreleasepool {
        CFDataRef cf = CFDataCreateWithBytesNoCopy(kCFAllocatorDefault, data, (CFIndex)data_len, kCFAllocatorNull);
        if (!cf) return bc_fail("CFDataCreate failed");
        CGImageSourceRef src = CGImageSourceCreateWithData(cf, NULL);
        CFRelease(cf);
        if (!src) return bc_fail("invalid image data");
        CGImageRef img = CGImageSourceCreateImageAtIndex(src, 0, NULL);
        CFRelease(src);
        if (!img) return bc_fail("cannot decode image");
        size_t w = CGImageGetWidth(img);
        size_t h = CGImageGetHeight(img);
        if (w == 0 || h == 0 || w > 16384 || h > 16384) {
            CGImageRelease(img);
            return bc_fail("unsupported image dimensions");
        }
        *out_w = (uint32_t)w;
        *out_h = (uint32_t)h;
        uint64_t need = (uint64_t)w * (uint64_t)h * 3ULL;
        *out_rgb_len = need;
        if (max_rgb_len < need) {
            CGImageRelease(img);
            return 0; // caller queries size first when max_rgb_len == 0
        }
        size_t rgba_len = w * h * 4;
        uint8_t *rgba = (uint8_t *)calloc(1, rgba_len);
        if (!rgba) { CGImageRelease(img); return bc_fail("oom decoding image"); }
        CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
        CGContextRef ctx = CGBitmapContextCreate(rgba, w, h, 8, w * 4, cs,
                                                 kCGImageAlphaPremultipliedLast | kCGBitmapByteOrder32Big);
        CGColorSpaceRelease(cs);
        if (!ctx) { free(rgba); CGImageRelease(img); return bc_fail("CGBitmapContextCreate failed"); }
        CGContextDrawImage(ctx, CGRectMake(0, 0, (CGFloat)w, (CGFloat)h), img);
        CGContextRelease(ctx);
        CGImageRelease(img);
        for (size_t i = 0, n = w * h; i < n; i++) {
            out_rgb[i * 3 + 0] = rgba[i * 4 + 0];
            out_rgb[i * 3 + 1] = rgba[i * 4 + 1];
            out_rgb[i * 3 + 2] = rgba[i * 4 + 2];
        }
        free(rgba);
        return 0;
    }
}
int32_t bc_cb_begin(uint64_t queue, uint64_t *out_cb, uint64_t *out_enc) {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [BC_OBJ(id<MTLCommandQueue>, queue) commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (!e) return bc_fail("no compute encoder");
        *out_cb = bc_keep(cb); *out_enc = bc_keep(e);
        return 0;
    }
}
int32_t bc_enc_pipeline(uint64_t enc, uint64_t pipe) {
    @autoreleasepool {
        [BC_OBJ(id<MTLComputeCommandEncoder>, enc) setComputePipelineState:BC_OBJ(id<MTLComputePipelineState>, pipe)];
        return 0;
    }
}
int32_t bc_enc_buffer(uint64_t enc, uint32_t index, uint64_t buf, uint64_t off) {
    @autoreleasepool {
        id<MTLBuffer> b = BC_OBJ(id<MTLBuffer>, buf);
        if (!b || off >= b.length || index > 30) return bc_fail("bad buffer binding");
        [BC_OBJ(id<MTLComputeCommandEncoder>, enc) setBuffer:b offset:off atIndex:index];
        return 0;
    }
}
int32_t bc_enc_u32s(uint64_t enc, uint32_t index, const uint32_t *src, size_t n) {
    if (n == 0 || n > 1024 || index > 30) return bc_fail("bad params binding");
    [BC_OBJ(id<MTLComputeCommandEncoder>, enc) setBytes:src length:n * 4 atIndex:index];
    return 0;
}
int32_t bc_enc_threadgroup_mem(uint64_t enc, uint32_t index, uint64_t bytes) {
    if (bytes % 16 != 0) return bc_fail("threadgroup memory must be a multiple of 16");
    [BC_OBJ(id<MTLComputeCommandEncoder>, enc) setThreadgroupMemoryLength:bytes atIndex:index];
    return 0;
}
int32_t bc_enc_dispatch(uint64_t enc, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t tx, uint32_t ty, uint32_t tz) {
    [BC_OBJ(id<MTLComputeCommandEncoder>, enc) dispatchThreadgroups:MTLSizeMake(gx, gy, gz)
                                              threadsPerThreadgroup:MTLSizeMake(tx, ty, tz)];
    return 0;
}
int32_t bc_enc_barrier(uint64_t enc) {
    [BC_OBJ(id<MTLComputeCommandEncoder>, enc) memoryBarrierWithScope:MTLBarrierScopeBuffers];
    return 0;
}
int32_t bc_cb_commit(uint64_t cb, uint64_t enc) {
    @autoreleasepool {
        id<MTLComputeCommandEncoder> e = (__bridge_transfer id<MTLComputeCommandEncoder>)(void *)(uintptr_t)enc;
        [e endEncoding];
        [BC_OBJ(id<MTLCommandBuffer>, cb) commit];
        return 0;
    }
}
int32_t bc_cb_wait(uint64_t cb, uint64_t *t0, uint64_t *t1) {
    @autoreleasepool {
        id<MTLCommandBuffer> c = (__bridge_transfer id<MTLCommandBuffer>)(void *)(uintptr_t)cb;
        [c waitUntilCompleted];
        *t0 = (uint64_t)(c.GPUStartTime * 1e9); *t1 = (uint64_t)(c.GPUEndTime * 1e9);
        if (c.status != MTLCommandBufferStatusCompleted) return bc_fail_ns(c.error, "command buffer failed");
        return 0;
    }
}
void bc_release(uint64_t h) {
    if (!h) return;
    @autoreleasepool {
        id o = (__bridge_transfer id)(void *)(uintptr_t)h;
        if ([o conformsToProtocol:@protocol(MTLResource)]) {
            [(id<MTLResource>)o setPurgeableState:MTLPurgeableStateEmpty];
        }
        (void)o;
    }
}
