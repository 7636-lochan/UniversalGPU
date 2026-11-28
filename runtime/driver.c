#include <math.h>
#include <stdio.h>
#include <stdlib.h>

extern void matmul(
    float* A_alloc, float* A_aligned, long A_offset, long A_size, long A_stride,
    float* B_alloc, float* B_aligned, long B_offset, long B_size, long B_stride,
    float* C_alloc, float* C_aligned, long C_offset, long C_size, long C_stride,
    long N
);

int main() {
    const int N = 4;
    float A[16], B[16], C[16], ref[16];
    for (int i = 0; i < 16; i++) {
        A[i] = (float)(i + 1);
        B[i] = (float)((i * 5) % 7);
        C[i] = -1.0f;
    }
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++) {
            float s = 0.0f;
            for (int k = 0; k < N; k++) s += A[i * N + k] * B[k * N + j];
            ref[i * N + j] = s;
        }
    matmul(A, A, 0, 16, 1, B, B, 0, 16, 1, C, C, 0, 16, 1, N);
    printf("Result C:\n");
    int bad = 0;
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            printf("%7.1f ", C[i * N + j]);
            if (fabsf(C[i * N + j] - ref[i * N + j]) > 1e-4f) bad++;
        }
        printf("\n");
    }
    if (bad) {
        printf("FAIL: %d/16 elements differ\n", bad);
        return 1;
    }
    printf("PASS: matches CPU reference\n");
    return 0;
}
