
#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <stdbool.h>
#include <pthread.h>
#define CHECK(x) do { cl_int e_ = (x); if (e_) { printf("%s: error %d\n", #x, e_); exit(3); } } while (0)
static cl_device_id device(const char *want) {
  cl_platform_id p[8]; cl_uint np = 0; clGetPlatformIDs(8, p, &np);
  for (cl_uint i = 0; i < np; i++) {
    char pn[256]; clGetPlatformInfo(p[i], CL_PLATFORM_NAME, 256, pn, 0); if (strcasecmp(pn, want)) continue;
    cl_device_id d; if (!clGetDeviceIDs(p[i], CL_DEVICE_TYPE_ALL, 1, &d, 0)) return d;
  }
  printf("no platform %s\n", want); exit(2);
}

#define N 512
static void host41(int i, int *d, int *o)
#include "body41.h"
static void host44(int i, int *d, int *o)
#include "body44.h"
struct view { int offset; long length; };
int main(int argc, char **argv) { // platform, 41 or 44, plain or ilgpu, builds, local size (0: the driver's)
  int which = atoi(argv[2]), ilgpu = !strcmp(argv[3], "ilgpu"), builds = atoi(argv[4]); size_t local = atoi(argv[5]), n = N;
  cl_device_id dev = device(argv[1]); cl_context c = clCreateContext(0, 1, &dev, 0, 0, 0); cl_command_queue q = clCreateCommandQueueWithProperties(c, dev, 0, 0);
  char file[64], name[64]; sprintf(file, "%s%d.cl", argv[3], which); sprintf(name, "Kernel_FlowKernel%d", which);
  static char src[200000]; FILE *f = fopen(file, "rb"); size_t len = fread(src, 1, sizeof src - 1, f); fclose(f); const char *t = src; (void)len;
  static int d[256], want[N], got[N]; unsigned s = 12345;
  for (int k = 0; k < 256; k++) { s = s * 1664525u + 1013904223u; unsigned hi = s >> 16; s = s * 1664525u + 1013904223u; d[k] = (int)(hi << 16 | s >> 16); }
  for (int k = 0; k < N; k++) (which == 41 ? host41 : host44)(k, d, want);
  cl_mem md = clCreateBuffer(c, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, sizeof d, d, 0), mo = clCreateBuffer(c, CL_MEM_READ_WRITE, sizeof got, 0, 0);
  int bad = 0; char text[4000] = "";
  for (int b = 0; b < builds; b++) {
    cl_int err; cl_program g = clCreateProgramWithSource(c, 1, &t, 0, 0); CHECK(clBuildProgram(g, 1, &dev, "-cl-std=CL3.0", 0, 0)); cl_kernel k = clCreateKernel(g, name, &err); CHECK(err);
    int fill = 0x7f7f7f7f, zero = 0; struct view v = { 0, 256 }, w = { 0, N };
    CHECK(clEnqueueFillBuffer(q, mo, &fill, 4, 0, sizeof got, 0, 0, 0));
    CHECK(clSetKernelArg(k, 0, sizeof md, &md)); CHECK(clSetKernelArg(k, 1, sizeof mo, &mo));
    if (ilgpu) { zero = N; CHECK(clSetKernelArg(k, 2, 4, &zero)); CHECK(clSetKernelArg(k, 3, sizeof v, &v)); CHECK(clSetKernelArg(k, 4, sizeof w, &w)); }
    CHECK(clEnqueueNDRangeKernel(q, k, 1, 0, &n, local ? &local : 0, 0, 0, 0));
    CHECK(clEnqueueReadBuffer(q, mo, CL_TRUE, 0, sizeof got, got, 0, 0, 0));
    int wrong = 0, never = 0, first = -1; for (int i = 0; i < N; i++) if (got[i] != want[i]) { if (!wrong++) first = i; never += got[i] == fill; }
    if (wrong) { bad++; char one[100]; sprintf(one, " [%d wrong, %d of them never written, first %d]", wrong, never, first); if (strlen(text) < 3000 && !strstr(text, one)) strcat(text, one); }
    clReleaseKernel(k); clReleaseProgram(g);
  }
  printf("%d of %d builds wrong%s\n", bad, builds, text); return bad != 0;
}
