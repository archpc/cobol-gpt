/* shim.c -- minimal C ABI over MLX tensor primitives.
 *
 * Contains NO transformer logic: no attention, no layers, no model
 * orchestration, no inference pipeline. Each function is a thin wrap of one
 * MLX C API call (tensor primitive, memory, or device op). All composition of
 * layers happens in COBOL.
 *
 * ABI: tensors are opaque int64 handles (the mlx_array ctx pointer). Results
 * are returned through an out-pointer because GnuCOBOL's CALL ... RETURNING
 * does not reliably preserve 64-bit C return values.
 */
#include <mlx/c/mlx.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static mlx_stream g_s;

static void errh(const char* msg, void* data) {
  (void)data;
  fprintf(stderr, "[mlx] %s\n", msg);
}

static mlx_array A_(const long long* h) {
  mlx_array a;
  a.ctx = (void*)(intptr_t)*h;
  return a;
}

/* ---- device / memory ---- */

void shim_init(const int* use_gpu) {
  mlx_set_error_handler(errh, NULL, NULL);
  mlx_device dev = mlx_device_new_type(*use_gpu ? MLX_GPU : MLX_CPU, 0);
  mlx_set_default_device(dev);
  g_s = *use_gpu ? mlx_default_gpu_stream_new() : mlx_default_cpu_stream_new();
}

void shim_version(char* buf, const int* buflen) {
  mlx_string s = mlx_string_new();
  mlx_version(&s);
  snprintf(buf, (size_t)*buflen, "%s", mlx_string_data(s));
  mlx_string_free(s);
}

void shim_sync(void) { mlx_synchronize(g_s); }

void shim_device_type(long long* out) {
  mlx_device d = mlx_device_new();
  mlx_get_default_device(&d);
  mlx_device_type t;
  mlx_device_get_type(&t, d);
  *out = (long long)t;
}

void shim_mem_active(long long* out) {
  size_t n = 0;
  mlx_get_active_memory(&n);
  *out = (long long)n;
}

void shim_mem_peak(long long* out) {
  size_t n = 0;
  mlx_get_peak_memory(&n);
  *out = (long long)n;
}

void shim_mem_clear(void) { mlx_clear_cache(); }

/* ---- construction / lifetime ---- */

void shim_new_f32(long long* r, const float* data, const int* ndim, const int* shape) {
  mlx_array a = mlx_array_new_data(data, shape, *ndim, MLX_FLOAT32);
  *r = (long long)(intptr_t)a.ctx;
}

/* Host I/O: read a byte range of a file into a new f32 tensor. */
void shim_load_f32(long long* r, const char* path, const long long* byte_off,
                   const int* ndim, const int* shape) {
  char p[512];
  snprintf(p, sizeof(p), "%s", path);
  for (int i = (int)strlen(p) - 1; i >= 0 && (p[i] == ' ' || p[i] == '\0'); i--) p[i] = 0;
  int n = 1;
  for (int i = 0; i < *ndim; i++) n *= shape[i];
  FILE* f = fopen(p, "rb");
  if (!f) { fprintf(stderr, "[shim] cannot open '%s'\n", p); *r = 0; return; }
  float* buf = (float*)malloc(sizeof(float) * (size_t)n);
  if (fseek(f, (long)*byte_off, SEEK_SET) != 0) { fclose(f); free(buf); *r = 0; return; }
  size_t got = fread(buf, sizeof(float), (size_t)n, f);
  fclose(f);
  if ((int)got != n) {
    fprintf(stderr, "[shim] short read %s (%zu of %d)\n", p, got, n);
    free(buf); *r = 0; return;
  }
  mlx_array a = mlx_array_new_data(buf, shape, *ndim, MLX_FLOAT32);
  *r = (long long)(intptr_t)a.ctx;
  free(buf);
}

void shim_const_f32(long long* r, const double* v) {
  mlx_array a = mlx_array_new_float32((float)*v);
  *r = (long long)(intptr_t)a.ctx;
}

void shim_free(const long long* h) { mlx_array_free(A_(h)); }

/* ---- introspection / host transfer ---- */

void shim_eval(const long long* h) { mlx_array_eval(A_(h)); }

void shim_numel(long long* out, const long long* h) { *out = (long long)mlx_array_size(A_(h)); }

void shim_ndim(long long* out, const long long* h) { *out = (long long)mlx_array_ndim(A_(h)); }

void shim_dim(long long* out, const long long* h, const int* axis) {
  *out = (long long)mlx_array_dim(A_(h), *axis);
}

/* Evaluate and copy host-visible f32 data out. Returns element count. */
void shim_to_f32(long long* out, const long long* h, float* dst) {
  mlx_array a = A_(h);
  mlx_array_eval(a);
  mlx_array c = mlx_array_new();
  /* Transposes/slices are strided views; materialize row-major before host read. */
  if (mlx_contiguous(&c, a, false, g_s)) { *out = -1; return; }
  mlx_array_eval(c);
  mlx_synchronize(g_s);
  const float* p = mlx_array_data_float32(c);
  size_t n = mlx_array_size(c);
  if (!p) { fprintf(stderr, "[shim] to_f32: no data\n"); *out = -1; return; }
  memcpy(dst, p, n * sizeof(float));
  *out = (long long)n;
  mlx_array_free(c);
}

/* ---- elementwise primitives ---- */

#define BIN(name, fn)                                                          \
  void shim_##name(long long* r, const long long* ha, const long long* hb) {   \
    mlx_array rr = mlx_array_new();                                            \
    if (fn(&rr, A_(ha), A_(hb), g_s)) { fprintf(stderr, "[shim] %s failed\n", #name); *r = 0; return; } \
    *r = (long long)(intptr_t)rr.ctx;                                          \
  }

#define UN(name, fn)                                                           \
  void shim_##name(long long* r, const long long* ha) {                        \
    mlx_array rr = mlx_array_new();                                            \
    if (fn(&rr, A_(ha), g_s)) { fprintf(stderr, "[shim] %s failed\n", #name); *r = 0; return; } \
    *r = (long long)(intptr_t)rr.ctx;                                          \
  }

BIN(add, mlx_add)
BIN(sub, mlx_subtract)
BIN(mul, mlx_multiply)
BIN(div, mlx_divide)
BIN(matmul, mlx_matmul)
BIN(pow, mlx_power)
BIN(maximum, mlx_maximum)
BIN(minimum, mlx_minimum)

void shim_where(long long* r, const long long* hc, const long long* ha, const long long* hb) {
  mlx_array rr = mlx_array_new();
  if (mlx_where(&rr, A_(hc), A_(ha), A_(hb), g_s)) { *r = 0; return; }
  *r = (long long)(intptr_t)rr.ctx;
}

UN(exp, mlx_exp)
UN(log, mlx_log)
UN(sqrt, mlx_sqrt)
UN(rsqrt, mlx_rsqrt)
UN(tanh, mlx_tanh)
UN(sigmoid, mlx_sigmoid)
UN(neg, mlx_negative)
UN(square, mlx_square)

/* ---- reductions (axis) ---- */

#define RED(name, fn)                                                          \
  void shim_##name(long long* r, const long long* ha, const int* axis,         \
                   const int* keepdims) {                                      \
    mlx_array rr = mlx_array_new();                                            \
    if (fn(&rr, A_(ha), *axis, *keepdims != 0, g_s)) { fprintf(stderr, "[shim] %s failed\n", #name); *r = 0; return; } \
    *r = (long long)(intptr_t)rr.ctx;                                          \
  }

RED(sum_axis, mlx_sum_axis)
RED(mean_axis, mlx_mean_axis)
RED(max_axis, mlx_max_axis)
RED(argmax_axis, mlx_argmax_axis)

void shim_var_axis(long long* r, const long long* ha, const int* axis, const int* keepdims) {
  mlx_array rr = mlx_array_new();
  if (mlx_var_axis(&rr, A_(ha), *axis, *keepdims != 0, 0, g_s)) { *r = 0; return; }
  *r = (long long)(intptr_t)rr.ctx;
}

void shim_softmax_axis(long long* r, const long long* ha, const int* axis) {
  mlx_array rr = mlx_array_new();
  if (mlx_softmax_axis(&rr, A_(ha), *axis, true, g_s)) { *r = 0; return; }
  *r = (long long)(intptr_t)rr.ctx;
}

/* ---- shape primitives ---- */

void shim_reshape(long long* r, const long long* ha, const int* ndim, const int* shape) {
  mlx_array rr = mlx_array_new();
  if (mlx_reshape(&rr, A_(ha), shape, (size_t)*ndim, g_s)) { *r = 0; return; }
  *r = (long long)(intptr_t)rr.ctx;
}

void shim_transpose(long long* r, const long long* ha, const int* ndim, const int* perm) {
  mlx_array rr = mlx_array_new();
  if (mlx_transpose_axes(&rr, A_(ha), perm, (size_t)*ndim, g_s)) { *r = 0; return; }
  *r = (long long)(intptr_t)rr.ctx;
}

void shim_slice(long long* r, const long long* ha, const int* ndim, const int* start,
                const int* stop, const int* strides) {
  mlx_array rr = mlx_array_new();
  if (mlx_slice(&rr, A_(ha), start, (size_t)*ndim, stop, (size_t)*ndim, strides,
                (size_t)*ndim, g_s)) { *r = 0; return; }
  *r = (long long)(intptr_t)rr.ctx;
}

void shim_concat(long long* r, const long long* ha, const long long* hb, const int* axis) {
  mlx_vector_array v = mlx_vector_array_new();
  mlx_vector_array_append_value(v, A_(ha));
  mlx_vector_array_append_value(v, A_(hb));
  mlx_array rr = mlx_array_new();
  if (mlx_concatenate_axis(&rr, v, *axis, g_s)) { *r = 0; return; }
  mlx_vector_array_free(v);
  *r = (long long)(intptr_t)rr.ctx;
}

void shim_take_axis(long long* r, const long long* ha, const long long* hidx, const int* axis) {
  mlx_array rr = mlx_array_new();
  if (mlx_take_axis(&rr, A_(ha), A_(hidx), *axis, g_s)) { *r = 0; return; }
  *r = (long long)(intptr_t)rr.ctx;
}

/* ---- utility: monotonic clock + host file write (no model logic) ---- */
#include <time.h>

void shim_now(long long* out) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  *out = (long long)ts.tv_sec * 1000000LL + (long long)(ts.tv_nsec / 1000);
}

void shim_write_f32(long long* out, const char* path, const float* data,
                    const long long* n) {
  char p[512];
  snprintf(p, sizeof(p), "%s", path);
  for (int i = (int)strlen(p) - 1; i >= 0 && p[i] == ' '; i--) p[i] = 0;
  FILE* f = fopen(p, "wb");
  if (!f) { *out = -1; return; }
  size_t w = fwrite(data, sizeof(float), (size_t)*n, f);
  fclose(f);
  *out = (long long)w;
}


void shim_write_text(long long* out, const char* path, const char* data,
                     const int* n) {
  char p[512];
  snprintf(p, sizeof(p), "%s", path);
  for (int i = (int)strlen(p) - 1; i >= 0 && p[i] == ' '; i--) p[i] = 0;
  FILE* f = fopen(p, "wb");
  if (!f) { *out = -1; return; }
  size_t w = fwrite(data, 1, (size_t)*n, f);
  fclose(f);
  *out = (long long)w;
}
