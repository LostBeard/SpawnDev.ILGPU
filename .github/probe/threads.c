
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

#define N 1024
static const char *SRC = "kernel void fill(global int *a, int x) { a[get_global_id(0)] = x; }\n"
  "kernel void sum(global int *c, global int *a, global int *b, int f, long o) { size_t i = get_global_id(0); c[i] = a[i] * f + b[i] + (int)o; }\n";
static cl_device_id dev; static cl_context c; static cl_command_queue shared; static cl_kernel fillK, sumK; static int own, all, launches; static int wrong;
static pthread_mutex_t mFill = PTHREAD_MUTEX_INITIALIZER, mSum = PTHREAD_MUTEX_INITIALIZER, mAll = PTHREAD_MUTEX_INITIALIZER; static pthread_barrier_t start;
#define LOCK(m) do { if (all) pthread_mutex_lock(&mAll); else pthread_mutex_lock(&m); } while (0)
#define UNLOCK(m) do { if (all) pthread_mutex_unlock(&mAll); else pthread_mutex_unlock(&m); } while (0)
static void fill(cl_command_queue q, cl_mem a, int x) {
  size_t n = N; LOCK(mFill); CHECK(clSetKernelArg(fillK, 0, sizeof a, &a)); CHECK(clSetKernelArg(fillK, 1, 4, &x)); CHECK(clEnqueueNDRangeKernel(q, fillK, 1, 0, &n, 0, 0, 0, 0)); UNLOCK(mFill);
}
static void *work(void *arg) {
  int id = (int)(long)arg; size_t n = N; cl_int err; static int buffers[8][N]; int *got = buffers[id];
  cl_command_queue q = own ? clCreateCommandQueueWithProperties(c, dev, 0, &err) : shared;
  cl_mem m[3]; for (int k = 0; k < 3; k++) { m[k] = clCreateBuffer(c, CL_MEM_READ_WRITE, N * 4, 0, &err); CHECK(err); }
  pthread_barrier_wait(&start);
  for (int k = 0; k < launches; k++) {
    int x = id * 10000 + k, y = id * 7 + k, f = id + 2; long o = id * 1000000L;
    fill(q, m[0], x); fill(q, m[1], y);
    LOCK(mSum);
    CHECK(clSetKernelArg(sumK, 0, sizeof(cl_mem), &m[2])); CHECK(clSetKernelArg(sumK, 1, sizeof(cl_mem), &m[0])); CHECK(clSetKernelArg(sumK, 2, sizeof(cl_mem), &m[1]));
    CHECK(clSetKernelArg(sumK, 3, 4, &f)); CHECK(clSetKernelArg(sumK, 4, 8, &o)); CHECK(clEnqueueNDRangeKernel(q, sumK, 1, 0, &n, 0, 0, 0, 0));
    UNLOCK(mSum);
    if (all) pthread_mutex_lock(&mAll);
    CHECK(clEnqueueReadBuffer(q, m[2], CL_TRUE, 0, N * 4, got, 0, 0, 0)); CHECK(clFinish(q));
    if (all) pthread_mutex_unlock(&mAll);
    for (int i = 0; i < N; i++) if (got[i] != x * f + y + (int)o) { __sync_fetch_and_add(&wrong, 1); break; }
  }
  for (int k = 0; k < 3; k++) clReleaseMemObject(m[k]);
  if (own) clReleaseCommandQueue(q);
  return 0;
}
int main(int argc, char **argv) { // platform, a queue each, one lock around everything, threads, launches
  own = atoi(argv[2]); all = atoi(argv[3]); int threads = atoi(argv[4]); launches = atoi(argv[5]); cl_int err;
  dev = device(argv[1]); c = clCreateContext(0, 1, &dev, 0, 0, 0); shared = clCreateCommandQueueWithProperties(c, dev, 0, 0);
  cl_program g = clCreateProgramWithSource(c, 1, &SRC, 0, 0); CHECK(clBuildProgram(g, 1, &dev, "-cl-std=CL3.0", 0, 0)); fillK = clCreateKernel(g, "fill", &err); CHECK(err); sumK = clCreateKernel(g, "sum", &err); CHECK(err);
  pthread_barrier_init(&start, 0, threads); pthread_t t[8]; for (long k = 0; k < threads; k++) pthread_create(&t[k], 0, work, (void *)k);
  for (int k = 0; k < threads; k++) pthread_join(t[k], 0);
  printf("%d of %d launches wrong\n", wrong, threads * launches); return wrong != 0;
}
