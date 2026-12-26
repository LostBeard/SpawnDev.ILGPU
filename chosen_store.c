// A store through a pointer that is chosen from two elements of a private array, then the array is read again.
//   cc chosen_store.c -lOpenCL -o chosen_store        Prints the wrong work-items of each kernel, with the optimizer and with -cl-opt-disable. Exit code 1 if there is one.
#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <stdio.h>
#include <stdlib.h>

static void check(cl_int error, const char* what) { if (error != CL_SUCCESS) { printf("%s: OpenCL error %d\n", what, error); exit(2); } }

static const char* source =
    "kernel void chosen(global int* o) {\n"
    "    int i = get_global_id(0); int a[8];\n"
    "    for (int k = 0; k < 8; k++) a[k] = i * k;\n"
    "    int* p = (i & 2) == 0 ? &a[i & 7] : &a[(i + 3) & 7];\n"
    "    *p += 1000;\n"
    "    o[i] = a[i & 7] - a[(i + 3) & 7] * 5;\n"
    "}\n"
    // the same with the index chosen, not the address
    "kernel void index(global int* o) {\n"
    "    int i = get_global_id(0); int a[8];\n"
    "    for (int k = 0; k < 8; k++) a[k] = i * k;\n"
    "    a[(i & 2) == 0 ? i & 7 : (i + 3) & 7] += 1000;\n"
    "    o[i] = a[i & 7] - a[(i + 3) & 7] * 5;\n"
    "}\n"
    // one of two arrays
    "kernel void arrays(global int* o) {\n"
    "    int i = get_global_id(0); int a[4], b[4];\n"
    "    for (int k = 0; k < 4; k++) { a[k] = i + k; b[k] = i * k; }\n"
    "    int* p = (i & 1) == 0 ? a : b;\n"
    "    p[1] += 1000;\n"
    "    o[i] = a[i & 3] + 7 * a[1] + 49 * b[1] + 343 * b[i & 3];\n"
    "}\n";

static int expected(int kernel, int i)
{
    if (kernel < 2) { int a[8]; for (int k = 0; k < 8; k++) a[k] = i * k; a[(i & 2) == 0 ? i & 7 : (i + 3) & 7] += 1000; return a[i & 7] - a[(i + 3) & 7] * 5; }
    int a[4], b[4]; for (int k = 0; k < 4; k++) { a[k] = i + k; b[k] = i * k; }
    ((i & 1) == 0 ? a : b)[1] += 1000; return a[i & 3] + 7 * a[1] + 49 * b[1] + 343 * b[i & 3];
}

int main(void)
{
    cl_platform_id platforms[16]; cl_uint count = 0; cl_device_id device = NULL; cl_int e; char text[4096];
    check(clGetPlatformIDs(16, platforms, &count), "clGetPlatformIDs");
    for (cl_uint i = 0; i < count && !device; i++) if (clGetDeviceIDs(platforms[i], CL_DEVICE_TYPE_ALL, 1, &device, NULL) != CL_SUCCESS) device = NULL;
    if (!device) { printf("no OpenCL device\n"); return 2; }
    clGetDeviceInfo(device, CL_DEVICE_NAME, sizeof text, text, NULL); printf("%s", text);
    clGetDeviceInfo(device, CL_DEVICE_VERSION, sizeof text, text, NULL); printf(", %s", text);
    clGetDeviceInfo(device, CL_DRIVER_VERSION, sizeof text, text, NULL); printf(", driver %s\n", text);
    cl_context context = clCreateContext(NULL, 1, &device, NULL, NULL, &e); check(e, "clCreateContext");
    cl_command_queue queue = clCreateCommandQueueWithProperties(context, device, NULL, &e); check(e, "clCreateCommandQueueWithProperties");
    static const char* names[] = { "chosen", "index", "arrays" }; static const char* options[] = { "", "-cl-opt-disable" };
    int wrong = 0;
    for (int c = 0; c < 2; c++)
    {
        cl_program program = clCreateProgramWithSource(context, 1, &source, NULL, &e); check(e, "clCreateProgramWithSource");
        if (clBuildProgram(program, 1, &device, options[c], NULL, NULL) != CL_SUCCESS) { clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, sizeof text, text, NULL); printf("%s\n", text); return 2; }
        for (int k = 0; k < 3; k++)
        {
            enum { N = 64 }; size_t n = N; cl_int o[N]; int bad = 0, first = -1;
            cl_kernel kernel = clCreateKernel(program, names[k], &e); check(e, names[k]);
            cl_mem out = clCreateBuffer(context, CL_MEM_READ_WRITE, sizeof o, NULL, &e); check(e, "clCreateBuffer");
            clSetKernelArg(kernel, 0, sizeof out, &out);
            check(clEnqueueNDRangeKernel(queue, kernel, 1, NULL, &n, NULL, 0, NULL, NULL), "clEnqueueNDRangeKernel");
            check(clEnqueueReadBuffer(queue, out, CL_TRUE, 0, sizeof o, o, 0, NULL, NULL), "clEnqueueReadBuffer");
            for (int i = 0; i < N; i++) if (o[i] != expected(k, i)) { if (first < 0) first = i; bad++; }
            printf("%-7s %-16s: %d of %d work-items wrong", names[k], options[c], bad, (int)N);
            if (bad) printf(", the first is %d: %d, expected %d", first, o[first], expected(k, first));
            printf("\n"); wrong += bad; clReleaseMemObject(out); clReleaseKernel(kernel);
        }
        clReleaseProgram(program);
    }
    return wrong != 0;
}
