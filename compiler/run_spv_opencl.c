#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static void check_err(cl_int err, const char *msg) {
    if (err != CL_SUCCESS) {
        fprintf(stderr, "OpenCL error (%d) at %s\n", err, msg);
        exit(1);
    }
}

static unsigned char *load_file(const char *path, size_t *out_size) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        perror(path);
        exit(1);
    }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    rewind(f);
    unsigned char *buf = (unsigned char *)malloc((size_t)sz);
    if (!buf || fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
        fprintf(stderr, "Failed reading %s\n", path);
        exit(1);
    }
    fclose(f);
    *out_size = (size_t)sz;
    return buf;
}

int main(int argc, char **argv) {
    const char *spv_path = (argc > 1) ? argv[1] : "vector_add.spv";
    const size_t n = 1000;
    const size_t local_ws = 64;
    const size_t global_ws = ((n + local_ws - 1) / local_ws) * local_ws;

    size_t spv_bytes = 0;
    unsigned char *spv = load_file(spv_path, &spv_bytes);

    cl_int err;
    cl_uint num_platforms = 0;
    check_err(clGetPlatformIDs(0, NULL, &num_platforms), "clGetPlatformIDs count");
    cl_platform_id *platforms = (cl_platform_id *)malloc(sizeof(cl_platform_id) * num_platforms);
    check_err(clGetPlatformIDs(num_platforms, platforms, NULL), "clGetPlatformIDs list");

    cl_platform_id chosen_platform = NULL;
    cl_device_id chosen_device = NULL;
    for (cl_uint p = 0; p < num_platforms && !chosen_device; ++p) {
        char pname[256] = {0};
        clGetPlatformInfo(platforms[p], CL_PLATFORM_NAME, sizeof(pname), pname, NULL);
        cl_uint num_devs = 0;
        if (clGetDeviceIDs(platforms[p], CL_DEVICE_TYPE_GPU, 0, NULL, &num_devs) == CL_SUCCESS && num_devs > 0) {
            cl_device_id *devs = (cl_device_id *)malloc(sizeof(cl_device_id) * num_devs);
            if (clGetDeviceIDs(platforms[p], CL_DEVICE_TYPE_GPU, num_devs, devs, NULL) == CL_SUCCESS) {
                chosen_platform = platforms[p];
                chosen_device = devs[0];
                printf("Using platform: %s\n", pname);
            }
            free(devs);
        }
    }
    if (!chosen_device) {
        fprintf(stderr, "No OpenCL GPU device found\n");
        return 1;
    }

    char dname[256] = {0};
    clGetDeviceInfo(chosen_device, CL_DEVICE_NAME, sizeof(dname), dname, NULL);
    printf("Using device:   %s\n", dname);

    cl_context ctx = clCreateContext(NULL, 1, &chosen_device, NULL, NULL, &err);
    check_err(err, "clCreateContext");

    cl_command_queue queue = clCreateCommandQueueWithProperties(ctx, chosen_device, NULL, &err);
    check_err(err, "clCreateCommandQueueWithProperties");

    cl_program prog = clCreateProgramWithIL(ctx, spv, spv_bytes, &err);
    check_err(err, "clCreateProgramWithIL");

    err = clBuildProgram(prog, 1, &chosen_device, NULL, NULL, NULL);
    if (err != CL_SUCCESS) {
        size_t log_sz = 0;
        clGetProgramBuildInfo(prog, chosen_device, CL_PROGRAM_BUILD_LOG, 0, NULL, &log_sz);
        char *log = (char *)malloc(log_sz + 1);
        clGetProgramBuildInfo(prog, chosen_device, CL_PROGRAM_BUILD_LOG, log_sz, log, NULL);
        log[log_sz] = '\0';
        fprintf(stderr, "Build log:\n%s\n", log);
        free(log);
        return 1;
    }

    cl_kernel kernel = clCreateKernel(prog, "vector_add", &err);
    check_err(err, "clCreateKernel");

    float *ha = (float *)malloc(sizeof(float) * n);
    float *hb = (float *)malloc(sizeof(float) * n);
    float *hc = (float *)calloc(n, sizeof(float));
    for (size_t i = 0; i < n; ++i) {
        ha[i] = (float)i * 1.5f;
        hb[i] = (float)(n - i) * 0.5f;
    }

    cl_mem ba = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(float) * n, ha, &err);
    check_err(err, "clCreateBuffer A");
    cl_mem bb = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(float) * n, hb, &err);
    check_err(err, "clCreateBuffer B");
    cl_mem bc = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, sizeof(float) * n, NULL, &err);
    check_err(err, "clCreateBuffer C");

    int64_t n_i64 = (int64_t)n;
    check_err(clSetKernelArg(kernel, 0, sizeof(cl_mem), &ba), "arg 0");
    check_err(clSetKernelArg(kernel, 1, sizeof(cl_mem), &bb), "arg 1");
    check_err(clSetKernelArg(kernel, 2, sizeof(cl_mem), &bc), "arg 2");
    check_err(clSetKernelArg(kernel, 3, sizeof(int64_t), &n_i64), "arg 3");

    check_err(clEnqueueNDRangeKernel(queue, kernel, 1, NULL, &global_ws, &local_ws, 0, NULL, NULL),
              "clEnqueueNDRangeKernel");
    check_err(clEnqueueReadBuffer(queue, bc, CL_TRUE, 0, sizeof(float) * n, hc, 0, NULL, NULL),
              "clEnqueueReadBuffer");

    int mismatches = 0;
    for (size_t i = 0; i < n; ++i) {
        float expected = ha[i] + hb[i];
        if (fabsf(hc[i] - expected) > 1e-5f) {
            if (mismatches < 10) {
                fprintf(stderr, "Mismatch at %zu: got %f, expected %f\n", i, hc[i], expected);
            }
            ++mismatches;
        }
    }

    if (mismatches == 0) {
        printf("PASS: Executed %s (%zu bytes) on GPU for %zu elements with 0 mismatches.\n",
               spv_path, spv_bytes, n);
    } else {
        printf("FAIL: %d mismatches out of %zu elements.\n", mismatches, n);
    }

    clReleaseMemObject(ba);
    clReleaseMemObject(bb);
    clReleaseMemObject(bc);
    clReleaseKernel(kernel);
    clReleaseProgram(prog);
    clReleaseCommandQueue(queue);
    clReleaseContext(ctx);
    free(ha);
    free(hb);
    free(hc);
    free(spv);
    free(platforms);
    return mismatches == 0 ? 0 : 1;
}
