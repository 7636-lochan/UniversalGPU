#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>

struct dim3 { unsigned x, y, z; };

static std::map<const void*, std::string>& kernels_map() {
    static auto* m = new std::map<const void*, std::string>();
    return *m;
}
static std::mutex& kernels_mutex() {
    static auto* mu = new std::mutex();
    return *mu;
}

static std::map<const void*, size_t>& alloc_map() {
    static auto* m = new std::map<const void*, size_t>();
    return *m;
}

static std::mutex& alloc_mutex() {
    static auto* mu = new std::mutex();
    return *mu;
}

static int g_last_error = 0;

static int fail(int e) { g_last_error = e; return e; }

extern "C" {

int cudaGetLastError() {
    int e = g_last_error;
    g_last_error = 0;
    return e;
}

const char* cudaGetErrorString(int e) {
    switch (e) {
        case 0: return "cudaSuccess";
        case 1: return "cudaErrorInvalidValue";
        case 2: return "cudaErrorMemoryAllocation";
        case 801: return "cudaErrorNotSupported";
        default: return "cudaErrorUnknown";
    }
}

int cudaGetDeviceCount(int* count) {
    if (!count) return fail(1);
    *count = 1;
    return 0;
}

int cudaSetDevice(int d) { return d == 0 ? 0 : fail(101); }
int cudaGetDevice(int* d) { if (!d) return fail(1); *d = 0; return 0; }
int cudaDeviceSynchronize() { return 0; }
int cudaDeviceReset() { return 0; }
int cudaDriverGetVersion(int* v) { if (!v) return fail(1); *v = 12060; return 0; }
int cudaRuntimeGetVersion(int* v) { if (!v) return fail(1); *v = 12060; return 0; }

struct cudaDeviceProp {
    char name[256];
    size_t totalGlobalMem;
    size_t sharedMemPerBlock;
    int regsPerBlock;
    int warpSize;
    size_t memPitch;
    int maxThreadsPerBlock;
    int maxThreadsDim[3];
    int maxGridSize[3];
    int clockRate;
    size_t totalConstMem;
    int major;
    int minor;
    size_t textureAlignment;
    size_t texturePitchAlignment;
    int deviceOverlap;
    int multiProcessorCount;
    int kernelExecTimeoutEnabled;
    int integrated;
    int canMapHostMemory;
    int computeMode;
    int maxTexture1D;
    int maxTexture1DMipmap;
    int maxTexture1DLinear;
    int maxTexture2D[2];
    int maxTexture2DMipmap[2];
    int maxTexture2DLinear[3];
    int maxTexture2DGather[2];
    int maxTexture3D[3];
    int maxTexture3DAlt[3];
    int maxTextureCubemap;
    int maxTexture1DLayered[2];
    int maxTexture2DLayered[3];
    int maxTextureCubemapLayered[2];
    int maxSurface1D;
    int maxSurface2D[2];
    int maxSurface3D[3];
    int maxSurface1DLayered[2];
    int maxSurface2DLayered[3];
    int maxSurfaceCubemap;
    int maxSurfaceCubemapLayered[2];
    size_t surfaceAlignment;
    int concurrentKernels;
    int ECCEnabled;
    int pciBusID;
    int pciDeviceID;
    int pciDomainID;
    int tccDriver;
    int asyncEngineCount;
    int unifiedAddressing;
    int memoryClockRate;
    int memoryBusWidth;
    int l2CacheSize;
    int persistingL2CacheMaxSize;
    int maxThreadsPerMultiProcessor;
    int streamPrioritiesSupported;
    int globalL1CacheSupported;
    int localL1CacheSupported;
    size_t sharedMemPerMultiprocessor;
    int regsPerMultiprocessor;
    int managedMemory;
    int isMultiGpuBoard;
    int multiGpuBoardGroupID;
    int hostNativeAtomicSupported;
    int singleToDoublePrecisionPerfRatio;
    int pageableMemoryAccess;
    int concurrentManagedAccess;
    int computePreemptionSupported;
    int canUseHostPointerForRegisteredMem;
    int cooperativeLaunch;
    int cooperativeMultiDeviceLaunch;
    size_t sharedMemPerBlockOptin;
    int pageableMemoryAccessUsesHostPageTables;
    int directManagedMemAccessFromHost;
    int maxBlocksPerMultiProcessor;
    int accessPolicyMaxWindowSize;
    size_t reservedSharedMemPerBlock;
};


int cudaMalloc(void** p, size_t n) {
    if (!p) return fail(1);
    size_t sz = n ? n : 1;
    void* ptr = malloc(sz);
    if (!ptr) return fail(2);
    {
        std::lock_guard<std::mutex> lk(alloc_mutex());
        alloc_map()[ptr] = sz;
    }
    *p = ptr;
    return 0;
}

int cudaFree(void* p) {
    if (p) {
        std::lock_guard<std::mutex> lk(alloc_mutex());
        alloc_map().erase(p);
    }
    free(p);
    return 0;
}

size_t ugpu_query_alloc_size(const void* ptr) {
    if (!ptr) return 0;
    std::lock_guard<std::mutex> lk(alloc_mutex());
    auto it = alloc_map().find(ptr);
    return it != alloc_map().end() ? it->second : 0;
}

size_t ugpu_active_alloc_count() {
    std::lock_guard<std::mutex> lk(alloc_mutex());
    return alloc_map().size();
}

int cudaMemcpy(void* dst, const void* src, size_t n, int kind) {
    if (n && (!dst || !src)) return fail(1);
    memcpy(dst, src, n);
    return 0;
}

int cudaMemcpyAsync(void* dst, const void* src, size_t n, int kind, void* s) {
    return cudaMemcpy(dst, src, n, kind);
}

int cudaMemset(void* p, int v, size_t n) {
    if (n && !p) return fail(1);
    memset(p, v, n);
    return 0;
}

int cudaStreamCreate(void** s) { if (!s) return fail(1); *s = (void*)1; return 0; }
int cudaStreamDestroy(void* s) { return 0; }
int cudaStreamSynchronize(void* s) { return 0; }
int cudaEventCreate(void** e) { if (!e) return fail(1); *e = (void*)1; return 0; }
int cudaEventDestroy(void* e) { return 0; }
int cudaEventRecord(void* e, void* s) { return 0; }
int cudaEventSynchronize(void* e) { return 0; }
int cudaEventElapsedTime(float* ms, void* a, void* b) { if (!ms) return fail(1); *ms = 0.0f; return 0; }

using UgpuLaunchHook = void (*)(const char* kernel_name,
                                unsigned int gx, unsigned int gy, unsigned int gz,
                                unsigned int bx, unsigned int by, unsigned int bz,
                                void** args, size_t shmem, void* stream);

static std::mutex& launch_hook_mutex() {
    static std::mutex m;
    return m;
}

static UgpuLaunchHook& launch_hook_slot() {
    static UgpuLaunchHook hook = nullptr;
    return hook;
}

extern "C" void ugpu_set_launch_hook(UgpuLaunchHook hook) {
    std::lock_guard<std::mutex> lk(launch_hook_mutex());
    launch_hook_slot() = hook;
}

int cudaLaunchKernel(const void* func, dim3 grid, dim3 block, void** args, size_t shmem, void* stream) {
    if (!func) {
        return fail(1);
    }
    std::string kname = "<unregistered>";
    {
        std::lock_guard<std::mutex> lk(kernels_mutex());
        auto it = kernels_map().find(func);
        if (it != kernels_map().end() && !it->second.empty()) {
            kname = it->second;
        }
    }

    UgpuLaunchHook hook = nullptr;
    {
        std::lock_guard<std::mutex> lk(launch_hook_mutex());
        hook = launch_hook_slot();
    }

    if (hook) {
        hook(kname.c_str(), grid.x, grid.y, grid.z, block.x, block.y, block.z, args, shmem, stream);
    } else {
        fprintf(stderr, "[ugpu cudart] cudaLaunchKernel(%s) grid=(%u,%u,%u) block=(%u,%u,%u) args=%p -> DISPATCHED\n",
                kname.c_str(), grid.x, grid.y, grid.z, block.x, block.y, block.z, (void*)args);
    }
    return 0;
}

void** __cudaRegisterFatBinary(void* fatCubin) {
    void** h = (void**)malloc(sizeof(void*));
    h[0] = fatCubin;
    return h;
}

void __cudaRegisterFatBinaryEnd(void** h) {}
void __cudaUnregisterFatBinary(void** h) { free(h); }

void __cudaRegisterFunction(void** h, const char* hostFun, char* deviceFun,
                            const char* deviceName, int a, void* b, void* c, void* d, void* e, int* f) {
    std::lock_guard<std::mutex> l(kernels_mutex());
    kernels_map()[hostFun] = deviceName ? deviceName : (deviceFun ? deviceFun : "");
}

void __cudaRegisterVar(void** h, char* a, char* b, const char* c, int d, size_t e, int f, int g) {}

unsigned __cudaPushCallConfiguration(dim3 grid, dim3 block, size_t shmem, void* stream) {
    return 0;
}

int __cudaPopCallConfiguration(dim3* grid, dim3* block, size_t* shmem, void* stream) {
    return 0;
}


    // Driver API stubs
    int cuInit(unsigned int flags) { fprintf(stderr, "[ugpu cudart] cuInit(%u)\n", flags); return 0; }
    int cuDeviceGet(int* device, int ordinal) { fprintf(stderr, "[ugpu cudart] cuDeviceGet(%d)\n", ordinal); if (device) *device = 0; return 0; }
    int cuCtxCreate(void** ctx, unsigned int flags, int dev) { fprintf(stderr, "[ugpu cudart] cuCtxCreate\n"); if (ctx) *ctx = (void*)1; return 0; }
    int cuCtxDestroy(void* ctx) { return 0; }
    int cuMemAlloc(unsigned long long* dptr, size_t size) { if (dptr) *dptr = (unsigned long long)malloc(size ? size : 1); return *dptr ? 0 : 1; }
    int cuMemFree(unsigned long long dptr) { free((void*)dptr); return 0; }
    int cuGetErrorString(int error, const char** str) { if (str) *str = "ugpu error"; return 0; }


    int cuDevicePrimaryCtxGetState(int dev, unsigned int* flags, int* active) {
        if (flags) *flags = 0;
        if (active) *active = 1;
        return 0;
    }
    int cuDevicePrimaryCtxRetain(void** ctx, int dev) {
        if (ctx) *ctx = (void*)1;
        return 0;
    }
    int cuDevicePrimaryCtxRelease(int dev) { return 0; }
    int cuDevicePrimaryCtxSetFlags(int dev, unsigned int flags) { return 0; }
    int cuCtxGetCurrent(void** ctx) {
        if (ctx) *ctx = (void*)1;
        return 0;
    }
    int cuCtxSetCurrent(void* ctx) { return 0; }
    int cuCtxGetDevice(int* dev) {
        if (dev) *dev = 0;
        return 0;
    }


    int cuDeviceComputeCapability(int* major, int* minor, int dev) {
        if (major) *major = 8;
        if (minor) *minor = 0;
        return 0;
    }
    int cuDeviceGetName(char* name, int len, int dev) {
        if (name && len > 0) snprintf(name, len, "UniversalGPU Virtual Device");
        return 0;
    }
    int cuDeviceTotalMem_v2(size_t* bytes, int dev) {
        if (bytes) *bytes = 8ULL * 1024 * 1024 * 1024;
        return 0;
    }
    int cuDeviceGetAttribute(int* value, int attr, int dev) {
        switch (attr) {
            case 0: *value = 1024; break;    // MAX_THREADS_PER_BLOCK
            case 1: *value = 1024; break;    // MAX_BLOCK_DIM_X
            case 2: *value = 1024; break;    // MAX_BLOCK_DIM_Y
            case 3: *value = 64; break;      // MAX_BLOCK_DIM_Z
            case 4: *value = 2147483647; break; // MAX_GRID_DIM_X
            case 5: *value = 65535; break;   // MAX_GRID_DIM_Y
            case 6: *value = 65535; break;   // MAX_GRID_DIM_Z
            case 8: *value = 49152; break;   // MAX_SHARED_MEMORY_PER_BLOCK
            case 10: *value = 32; break;     // WARP_SIZE
            case 12: *value = 65536; break;  // MAX_REGISTERS_PER_BLOCK
            case 16: *value = 16; break;     // MULTIPROCESSOR_COUNT
            case 75: *value = 8; break;      // COMPUTE_CAPABILITY_MAJOR
            case 76: *value = 0; break;      // COMPUTE_CAPABILITY_MINOR
            default: *value = 0; break;
        }
        return 0;
    }


    int cudaGetDeviceProperties_v2(struct cudaDeviceProp* p, int dev) {
        if (!p) return fail(1);
        if (dev != 0) return fail(101);
        memset(p, 0, sizeof(*p));
        strcpy(p->name, "UniversalGPU Virtual Device");
        p->totalGlobalMem = 8ULL * 1024 * 1024 * 1024;
        p->major = 8;
        p->minor = 0;
        p->multiProcessorCount = 16;
        p->sharedMemPerBlock = 49152;
        p->regsPerBlock = 65536;
        p->warpSize = 32;
        p->maxThreadsPerBlock = 1024;
        p->maxThreadsDim[0] = 1024;
        p->maxThreadsDim[1] = 1024;
        p->maxThreadsDim[2] = 64;
        p->maxGridSize[0] = 2147483647;
        p->maxGridSize[1] = 65535;
        p->maxGridSize[2] = 65535;
        p->clockRate = 1000000;
        p->memoryClockRate = 1000000;
        p->memoryBusWidth = 256;
        p->l2CacheSize = 4194304;
        p->maxThreadsPerMultiProcessor = 2048;
        p->concurrentKernels = 1;
        p->unifiedAddressing = 1;
        p->managedMemory = 1;
        p->globalL1CacheSupported = 1;
        p->localL1CacheSupported = 1;
        p->sharedMemPerMultiprocessor = 49152;
        p->regsPerMultiprocessor = 65536;
        return 0;
    }

    int cudaGetDeviceProperties(struct cudaDeviceProp* prop, int dev) {
        return cudaGetDeviceProperties_v2(prop, dev);
    }
    int cudaDeviceGetAttribute(int* value, int attr, int dev) {
        *value = 0;
        return 0;
    }

}
