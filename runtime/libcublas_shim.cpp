#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {
enum : int { kOk = 0, kNotInitialized = 1, kInvalidValue = 7, kNotSupported = 15 };
constexpr int kCudaRealF32 = 0;

struct Handle {
    void* stream = nullptr;
    int math_mode = 0;
    int pointer_mode = 0;
    void* workspace = nullptr;
    size_t workspace_size = 0;
};

bool trace_on() {
    static const bool on = std::getenv("UGPU_TRACE") != nullptr;
    return on;
}

template <typename T>
void ref_gemm(int ta, int tb, int m, int n, int k, T alpha, const T* A, long lda, const T* B,
              long ldb, T beta, T* C, long ldc) {
    for (int j = 0; j < n; j++) {
        T* c = C + (size_t)j * ldc;
        if (beta == T(0)) {
            for (int i = 0; i < m; i++) c[i] = T(0);
        } else if (beta != T(1)) {
            for (int i = 0; i < m; i++) c[i] *= beta;
        }
        if (alpha == T(0)) continue;
        for (int l = 0; l < k; l++) {
            T b = alpha * (tb == 0 ? B[l + (size_t)j * ldb] : B[j + (size_t)l * ldb]);
            if (ta == 0) {
                const T* a = A + (size_t)l * lda;
                for (int i = 0; i < m; i++) c[i] += a[i] * b;
            } else {
                for (int i = 0; i < m; i++) c[i] += A[l + (size_t)i * lda] * b;
            }
        }
    }
}

template <typename T>
int gemm_checked(Handle* h, int ta, int tb, int m, int n, int k, const T* alpha, const T* A,
                 int lda, const T* B, int ldb, const T* beta, T* C, int ldc) {
    if (!h) return kNotInitialized;
    if (ta < 0 || ta > 2 || tb < 0 || tb > 2 || m < 0 || n < 0 || k < 0) return kInvalidValue;
    if (!alpha || !beta) return kInvalidValue;
    int a_rows = (ta == 0) ? m : k;
    int b_rows = (tb == 0) ? k : n;
    if (lda < std::max(1, a_rows) || ldb < std::max(1, b_rows) || ldc < std::max(1, m))
        return kInvalidValue;
    if (m == 0 || n == 0) return kOk;
    if ((!A || !B) && k > 0 && *alpha != T(0)) return kInvalidValue;
    if (!C) return kInvalidValue;
    ref_gemm<T>(ta, tb, m, n, k, *alpha, A, lda, B, ldb, *beta, C, ldc);
    return kOk;
}
}  // namespace

extern "C" {
int cublasCreate_v2(void** handle) {
    if (!handle) return kInvalidValue;
    *handle = new Handle;
    if (trace_on()) std::fprintf(stderr, "[ugpu cublas] cublasCreate\n");
    return kOk;
}
int cublasDestroy_v2(void* handle) {
    delete static_cast<Handle*>(handle);
    return kOk;
}
int cublasSetStream_v2(void* handle, void* stream) {
    if (!handle) return kNotInitialized;
    static_cast<Handle*>(handle)->stream = stream;
    return kOk;
}
int cublasSetMathMode(void* handle, int mode) {
    if (!handle) return kNotInitialized;
    static_cast<Handle*>(handle)->math_mode = mode;
    return kOk;
}
int cublasSetPointerMode_v2(void* handle, int mode) {
    if (!handle) return kNotInitialized;
    static_cast<Handle*>(handle)->pointer_mode = mode;
    return kOk;
}
int cublasSgemm_v2(void* handle, int ta, int tb, int m, int n, int k, const float* alpha,
                   const float* A, int lda, const float* B, int ldb, const float* beta, float* C,
                   int ldc) {
    if (trace_on())
        std::fprintf(stderr, "[ugpu cublas] Sgemm ta=%d tb=%d m=%d n=%d k=%d\n", ta, tb, m, n, k);
    return gemm_checked<float>(static_cast<Handle*>(handle), ta, tb, m, n, k, alpha, A, lda, B,
                               ldb, beta, C, ldc);
}
int cublasDgemm_v2(void* handle, int ta, int tb, int m, int n, int k, const double* alpha,
                   const double* A, int lda, const double* B, int ldb, const double* beta,
                   double* C, int ldc) {
    return gemm_checked<double>(static_cast<Handle*>(handle), ta, tb, m, n, k, alpha, A, lda, B,
                                ldb, beta, C, ldc);
}
int cublasCreate(void** h) { return cublasCreate_v2(h); }
int cublasDestroy(void* h) { return cublasDestroy_v2(h); }
int cublasSetStream(void* h, void* s) { return cublasSetStream_v2(h, s); }
int cublasSgemm(void* handle, int ta, int tb, int m, int n, int k, const float* alpha,
                const float* A, int lda, const float* B, int ldb, const float* beta, float* C,
                int ldc) {
    return cublasSgemm_v2(handle, ta, tb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}
}
