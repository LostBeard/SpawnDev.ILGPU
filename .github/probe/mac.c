
#include <OpenCL/opencl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define CHECK(x) do { cl_int e_ = (x); if (e_) { printf("%s: error %d\n", #x, e_); return; } } while (0)
static void text(cl_device_id d, cl_device_info i, const char *n) { static char b[16384]; b[0] = 0; cl_int e = clGetDeviceInfo(d, i, sizeof b, b, 0); printf("  %s: %s (%d)\n", n, b, e); }
static void num(cl_device_id d, cl_device_info i, const char *n) { cl_ulong v = 0; size_t s = 0; cl_int e = clGetDeviceInfo(d, i, sizeof v, &v, &s); printf("  %s: %llu (%d, %zu bytes)\n", n, (unsigned long long)v, e, s); }
static const char *SRC =
"kernel void groups(global const int *a, global int *o, global int *c, local int *t) {\n"
"  int l = get_local_id(0), n = get_local_size(0), g = get_group_id(0);\n"
"  t[l] = a[get_global_id(0)]; barrier(CLK_LOCAL_MEM_FENCE);\n"
"  int s = 0; for (int i = 0; i <= l; i++) s += t[i];\n"
"  barrier(CLK_LOCAL_MEM_FENCE); if (l == 0) t[0] = 0; barrier(CLK_LOCAL_MEM_FENCE);\n"
"  atomic_add(&t[0], s); barrier(CLK_LOCAL_MEM_FENCE);\n"
"  atomic_add(&c[0], 1); atomic_max(&c[1], s); o[get_global_id(0)] = s + (t[0] << 0) * (g & 1);\n"
"}\n"
"kernel void longs(global const int *a, global long *o) { int i = get_global_id(0); long v = (long)a[i] * 0x123456789L + i; o[i] = (v >> 7) ^ (v / 1000003L) ^ (long)mul_hi((ulong)v, 0x9E3779B97F4A7C15UL); }\n";
static void run(cl_device_id d) {
  cl_int e; cl_context x = clCreateContext(0, 1, &d, 0, 0, &e); CHECK(e); cl_command_queue q = clCreateCommandQueue(x, d, CL_QUEUE_PROFILING_ENABLE, &e); CHECK(e);
  cl_program p = clCreateProgramWithSource(x, 1, &SRC, 0, &e); CHECK(e); e = clBuildProgram(p, 1, &d, "-cl-std=CL1.2", 0, 0);
  static char log[65536]; clGetProgramBuildInfo(p, d, CL_PROGRAM_BUILD_LOG, sizeof log, log, 0); printf("  build: %d %s\n", e, log); if (e) return;
  enum { N = 64 * 1024 }; static int a[N], o[N], c[2]; static long long lo[N]; for (int i = 0; i < N; i++) a[i] = i * 7919 % 101 - 50;
  cl_mem ma = clCreateBuffer(x, CL_MEM_COPY_HOST_PTR, sizeof a, a, &e), mo = clCreateBuffer(x, 0, sizeof o, 0, &e), ml = clCreateBuffer(x, 0, sizeof lo, 0, &e);
  for (int w = 16; w <= 1024; w *= 4) {
    cl_kernel k = clCreateKernel(p, "groups", &e); CHECK(e); c[0] = 0; c[1] = -1000000; cl_mem mc = clCreateBuffer(x, CL_MEM_COPY_HOST_PTR, sizeof c, c, &e);
    size_t mw = 0; clGetKernelWorkGroupInfo(k, d, CL_KERNEL_WORK_GROUP_SIZE, sizeof mw, &mw, 0); size_t pm = 0; clGetKernelWorkGroupInfo(k, d, CL_KERNEL_PREFERRED_WORK_GROUP_SIZE_MULTIPLE, sizeof pm, &pm, 0);
    if ((size_t)w > mw) { printf("  groups of %d: the kernel allows %zu\n", w, mw); continue; }
    clSetKernelArg(k, 0, sizeof ma, &ma); clSetKernelArg(k, 1, sizeof mo, &mo); clSetKernelArg(k, 2, sizeof mc, &mc); clSetKernelArg(k, 3, w * sizeof(int), 0);
    size_t G = N, L = w; cl_event ev; CHECK(clEnqueueNDRangeKernel(q, k, 1, 0, &G, &L, 0, 0, &ev)); CHECK(clEnqueueReadBuffer(q, mo, 1, 0, sizeof o, o, 0, 0, 0)); CHECK(clEnqueueReadBuffer(q, mc, 1, 0, sizeof c, c, 0, 0, 0));
    int bad = 0, top = -1000000; for (int g = 0; g < N / w; g++) { int s = 0, t = 0; for (int i = 0; i < w; i++) { s += a[g * w + i]; t += s; } s = 0; for (int i = 0; i < w; i++) { s += a[g * w + i]; if (s > top) top = s; bad += o[g * w + i] != s + t * (g & 1); } }
    cl_ulong t0 = 0, t1 = 0; clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, 8, &t0, 0); clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, 8, &t1, 0);
    printf("  groups of %d: %d wrong, count %d of %d, max %d of %d, %llu ns, kernel allows %zu, multiple %zu\n", w, bad, c[0], N, c[1], top, (unsigned long long)(t1 - t0), mw, pm);
  }
  cl_kernel k = clCreateKernel(p, "longs", &e); CHECK(e); clSetKernelArg(k, 0, sizeof ma, &ma); clSetKernelArg(k, 1, sizeof ml, &ml); size_t G = N;
  CHECK(clEnqueueNDRangeKernel(q, k, 1, 0, &G, 0, 0, 0, 0)); CHECK(clEnqueueReadBuffer(q, ml, 1, 0, sizeof lo, lo, 0, 0, 0));
  int bad = 0; for (int i = 0; i < N; i++) { long long v = (long long)a[i] * 0x123456789LL + i; bad += lo[i] != ((v >> 7) ^ (v / 1000003LL) ^ (long long)(((unsigned __int128)(unsigned long long)v * 0x9E3779B97F4A7C15ULL) >> 64)); }
  printf("  64-bit integers: %d wrong\n", bad);
}
static void take(cl_device_id d, int n, char **f) {
  cl_int e; cl_context x = clCreateContext(0, 1, &d, 0, 0, &e); CHECK(e); int good = 0, bad = 0; static char s[1 << 22], log[65536];
  for (int i = 0; i < n; i++) {
    FILE *h = fopen(f[i], "rb"); if (!h) continue; size_t l = fread(s, 1, sizeof s - 1, h); fclose(h); s[l] = 0; const char *t = s; if (!memcmp(s, "\xEF\xBB\xBF", 3)) t += 3;
    cl_program p = clCreateProgramWithSource(x, 1, &t, 0, &e); e = clBuildProgram(p, 1, &d, "-cl-std=CL1.2", 0, 0);
    if (!e) good++; else { bad++; log[0] = 0; clGetProgramBuildInfo(p, d, CL_PROGRAM_BUILD_LOG, sizeof log, log, 0); char *m = strstr(log, "error:"); if (!m) m = log; char *z = strchr(m, '\n'); if (z) *z = 0; const char *b = strrchr(f[i], '/'); printf("REFUSED %d | %.160s | %s\n", e, m, b ? b + 1 : f[i]); }
    clReleaseProgram(p);
  }
  printf("TAKEN %d, refused %d\n", good, bad);
}
int main(int c, char **v) {
  cl_platform_id p[8]; cl_uint np = 0; printf("platforms: %d", clGetPlatformIDs(8, p, &np)); printf(" %u\n", np);
  for (cl_uint i = 0; i < np; i++) {
    char b[256]; clGetPlatformInfo(p[i], CL_PLATFORM_VERSION, 256, b, 0); printf("PLATFORM %s\n", b); cl_device_id d[8]; cl_uint nd = 0; clGetDeviceIDs(p[i], CL_DEVICE_TYPE_ALL, 8, d, &nd);
    for (cl_uint j = 0; j < nd; j++) {
      printf("DEVICE %u\n", j); text(d[j], CL_DEVICE_NAME, "name"); text(d[j], CL_DEVICE_VENDOR, "vendor"); text(d[j], CL_DEVICE_VERSION, "version"); text(d[j], CL_DEVICE_OPENCL_C_VERSION, "C"); text(d[j], CL_DRIVER_VERSION, "driver");
      text(d[j], CL_DEVICE_EXTENSIONS, "extensions"); num(d[j], CL_DEVICE_TYPE, "type"); num(d[j], CL_DEVICE_MAX_COMPUTE_UNITS, "units"); num(d[j], CL_DEVICE_MAX_WORK_GROUP_SIZE, "group"); num(d[j], CL_DEVICE_LOCAL_MEM_SIZE, "local memory");
      num(d[j], CL_DEVICE_LOCAL_MEM_TYPE, "local memory type"); num(d[j], CL_DEVICE_GLOBAL_MEM_SIZE, "memory"); num(d[j], CL_DEVICE_MAX_MEM_ALLOC_SIZE, "allocation"); num(d[j], CL_DEVICE_ADDRESS_BITS, "address bits"); num(d[j], CL_DEVICE_MAX_PARAMETER_SIZE, "parameters");
      num(d[j], CL_DEVICE_MEM_BASE_ADDR_ALIGN, "alignment, bits"); num(d[j], CL_DEVICE_DOUBLE_FP_CONFIG, "double"); num(d[j], CL_DEVICE_SINGLE_FP_CONFIG, "float"); num(d[j], CL_DEVICE_VENDOR_ID, "vendor id");
      size_t z[3] = {0}; clGetDeviceInfo(d[j], CL_DEVICE_MAX_WORK_ITEM_SIZES, sizeof z, z, 0); printf("  group sizes: %zu %zu %zu\n", z[0], z[1], z[2]);
      run(d[j]); if (c > 1) take(d[j], c - 1, v + 1);
    }
  }
}
