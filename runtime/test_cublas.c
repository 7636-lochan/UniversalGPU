#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern int cudaMalloc(void**, size_t);
extern int cudaFree(void*);
extern int cudaMemcpy(void*, const void*, size_t, int);
extern int cublasCreate_v2(void**);
extern int cublasDestroy_v2(void*);
extern int cublasSgemm_v2(void*, int, int, int, int, int, const float*, const float*, int,
                          const float*, int, const float*, float*, int);

#define H2D 1
#define D2H 2

static int g_failures = 0;
static float val(int i) { return (float)((i * 37 + 11) % 17 - 8) / 8.0f; }

static double elem(const float* M, int ld, int trans, int r, int c) {
    return trans ? M[c + (size_t)r * ld] : M[r + (size_t)c * ld];
}

static void report(const char* name, int ok) {
    printf("  %-44s %s\n", name, ok ? "PASS" : "FAIL");
    if (!ok) g_failures++;
}

static void run_case(void* h, const char* name, int ta, int tb, int m, int n, int k, float alpha,
                     float beta, int pad, int nan_c, int off) {
    int ar = ta ? k : m, ac = ta ? m : k;
    int br = tb ? n : k, bc = tb ? k : n;
    int lda = ar + pad, ldb = br + pad, ldc = m + pad;
    size_t na = (size_t)lda * ac, nb = (size_t)ldb * bc, nc = (size_t)ldc * n;

    float *hA = malloc(na * 4), *hB = malloc(nb * 4), *hC = malloc(nc * 4);
    float *hOut = malloc(nc * 4), *ref = calloc(nc, 4);
    for (size_t i = 0; i < na; i++) hA[i] = val((int)i);
    for (size_t i = 0; i < nb; i++) hB[i] = val((int)i + 5);
    for (size_t i = 0; i < nc; i++) {
        int row = (int)(i % ldc);
        hC[i] = row >= m ? 777.0f : (nan_c ? NAN : val((int)i + 9));
    }

    for (int j = 0; j < n; j++)
        for (int i = 0; i < m; i++) {
            double sum = 0;
            for (int l = 0; l < k; l++) sum += elem(hA, lda, ta, i, l) * elem(hB, ldb, tb, l, j);
            ref[i + (size_t)j * ldc] =
                (float)(alpha * sum + (beta == 0.0f ? 0.0 : beta * hC[i + (size_t)j * ldc]));
        }

    float *dA, *dB, *dC;
    cudaMalloc((void**)&dA, (na + off) * 4);
    cudaMalloc((void**)&dB, (nb + off) * 4);
    cudaMalloc((void**)&dC, (nc + off) * 4);
    cudaMemcpy(dA + off, hA, na * 4, H2D);
    cudaMemcpy(dB + off, hB, nb * 4, H2D);
    cudaMemcpy(dC + off, hC, nc * 4, H2D);

    int st = cublasSgemm_v2(h, ta, tb, m, n, k, &alpha, dA + off, lda, dB + off, ldb, &beta,
                            dC + off, ldc);
    cudaMemcpy(hOut, dC + off, nc * 4, D2H);

    int ok = (st == 0);
    for (int j = 0; j < n && ok; j++)
        for (int i = 0; i < ldc && ok; i++) {
            size_t idx = i + (size_t)j * ldc;
            if (i >= m) {
                if (hOut[idx] != 777.0f) ok = 0;
            } else if (!(fabs(hOut[idx] - ref[idx]) <= 1e-4 + 1e-4 * fabs(ref[idx]))) {
                ok = 0;
            }
        }
    report(name, ok);

    cudaFree(dA); cudaFree(dB); cudaFree(dC);
    free(hA); free(hB); free(hC); free(hOut); free(ref);
}

int main(void) {
    void* h = NULL;
    if (cublasCreate_v2(&h) != 0) { printf("cublasCreate_v2 failed\n"); return 1; }

    printf("Known-answer test (hand-computed, column-major):\n");
    {
        float A[4] = {1, 2, 3, 4}, B[4] = {5, 6, 7, 8}, C[4] = {0, 0, 0, 0};
        float alpha = 1.0f, beta = 0.0f, expect[4] = {23, 34, 31, 46};
        int st = cublasSgemm_v2(h, 0, 0, 2, 2, 2, &alpha, A, 2, B, 2, &beta, C, 2);
        report("2x2 known answer", st == 0 && memcmp(C, expect, sizeof C) == 0);
    }

    printf("Randomized cases vs independent reference:\n");
    run_case(h, "8x8x16  N,N  alpha=1 beta=0", 0, 0, 8, 8, 16, 1.0f, 0.0f, 0, 0, 0);
    run_case(h, "5x7x3   N,N  alpha=1.5 beta=0.5 pad=2", 0, 0, 5, 7, 3, 1.5f, 0.5f, 2, 0, 0);
    run_case(h, "5x7x3   T,N", 1, 0, 5, 7, 3, 1.5f, 0.5f, 2, 0, 0);
    run_case(h, "5x7x3   N,T", 0, 1, 5, 7, 3, 1.5f, 0.5f, 2, 0, 0);
    run_case(h, "5x7x3   T,T", 1, 1, 5, 7, 3, 1.5f, 0.5f, 2, 0, 0);
    run_case(h, "beta=0 with NaN-filled C", 0, 0, 6, 4, 9, 1.0f, 0.0f, 0, 1, 0);
    run_case(h, "interior device pointers (offset 3)", 0, 0, 8, 8, 16, 1.0f, 0.0f, 1, 0, 3);
    run_case(h, "k=1 outer product", 0, 0, 4, 5, 1, 2.0f, 1.0f, 0, 0, 0);

    cublasDestroy_v2(h);
    printf(g_failures ? "\n%d FAILURE(S)\n" : "\nALL PASSED\n", g_failures);
    return g_failures ? 1 : 0;
}
