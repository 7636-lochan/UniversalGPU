#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>

struct dim3 { unsigned x, y, z; };

static std::map<const void*, std::string> g_kernels;
static std::mutex g_mu;
static thread_local int g_last_error = 0;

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
    int major;
    int minor;
    int multiProcessorCount;
};

int cudaGetDeviceProperties_v2(void* prop, int dev) {
    if (!prop) return fail(1);
    if (dev != 0) return fail(101);
    struct cudaDeviceProp* p = (struct cudaDeviceProp*)prop;
    strcpy(p->name, "UniversalGPU Virtual Device");
    p->totalGlobalMem = 8ULL * 1024 * 1024 * 1024;
    p->major = 8;
    p->minor = 0;
    p->multiProcessorCount = 16;
    return 0;
}
int cudaGetDeviceProperties(void* prop, int dev) { return cudaGetDeviceProperties_v2(prop, dev); }

int cudaMalloc(void** p, size_t n) {
    if (!p) return fail(1);
    *p = malloc(n ? n : 1);
    return *p ? 0 : fail(2);
}

int cudaFree(void* p) {
    free(p);
    return 0;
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

int cudaLaunchKernel(const void* func, dim3 grid, dim3 block, void** args, size_t shmem, void* stream) {
    const char* name = "<unregistered>";
    auto it = g_kernels.find(func);
    if (it != g_kernels.end()) name = it->second.c_str();
    fprintf(stderr, "[ugpu cudart] cudaLaunchKernel(%s) grid=(%u,%u,%u) block=(%u,%u,%u) -> NOT EXECUTED\n",
            name, grid.x, grid.y, grid.z, block.x, block.y, block.z);
    return fail(801);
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
    std::lock_guard<std::mutex> l(g_mu);
    g_kernels[hostFun] = deviceName ? deviceName : (deviceFun ? deviceFun : "");
}

void __cudaRegisterVar(void** h, char* a, char* b, const char* c, int d, size_t e, int f, int g) {}

unsigned __cudaPushCallConfiguration(dim3 grid, dim3 block, size_t shmem, void* stream) {
    return 0;
}

int __cudaPopCallConfiguration(dim3* grid, dim3* block, size_t* shmem, void* stream) {
    return 0;
}

}
