//! The CUDA backend, built on [`cudarc`].
//!
//! [`Cuda`] is a zero-sized marker type. Its [`Backend::Storage`] is a
//! `CudaSlice<T>` (which is `Clone` via a deep device-to-device copy, so
//! `Arc::make_mut` in the in-place ops gets a unique buffer, mirroring the CPU
//! backend's `Vec<T>`), and its [`BackendDevice::Device`] is an
//! `Arc<CudaContext>`.
//!
//! Elementwise, reduction, comparison, and cast ops are compiled from CUDA C at
//! runtime via NVRTC and launched on the device's default (legacy) stream.
//! Matrix multiplication is delegated to cuBLAS. This first version covers
//! `f32`, `f64`, and `bool`; integer tiers follow in a later pass.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use cudarc::cublas::sys::cublasOperation_t;
use cudarc::cublas::{CudaBlas, Gemm, GemmConfig, StridedBatchedConfig};
pub use cudarc::driver::CudaContext;

use cudarc::driver::{
    CudaFunction, CudaModule, CudaSlice, CudaStream, DeviceRepr, LaunchConfig, PushKernelArg,
    ValidAsZeroBits,
};
use cudarc::nvrtc::{Ptx, compile_ptx};

use crate::backend::traits::{
    Backend, BackendDevice, CastOps, EqOps, FloatOps, FloatPredicateOps, NumericOps, OrdOps,
    SelectOps, SignedOps,
};
use crate::dtype::traits::Numeric;
use crate::layout::Layout;

// --- op codes (mirrored in the CUDA source below) -------------------------

const UNARY_NEG: i32 = 0;
const UNARY_ABS: i32 = 1;
const UNARY_SIGNUM: i32 = 2;
const UNARY_SQRT: i32 = 3;
const UNARY_EXP: i32 = 4;
const UNARY_LN: i32 = 5;
const UNARY_FLOOR: i32 = 6;
const UNARY_CEIL: i32 = 7;
const UNARY_ROUND: i32 = 8;
const UNARY_TANH: i32 = 9;
const UNARY_SINH: i32 = 10;
const UNARY_COSH: i32 = 11;
const UNARY_SIN: i32 = 12;
const UNARY_COS: i32 = 13;
const UNARY_TAN: i32 = 14;
const UNARY_LOG2: i32 = 15;
const UNARY_LOG10: i32 = 16;
const UNARY_EXP2: i32 = 17;
const UNARY_RECIP: i32 = 18;
const UNARY_LN1P: i32 = 19;
const UNARY_EXPM1: i32 = 20;
const UNARY_RSQRT: i32 = 21;
const UNARY_SIGMOID: i32 = 22;
const UNARY_RELU: i32 = 23;
const UNARY_SILU: i32 = 24;

const BINARY_ADD: i32 = 0;
const BINARY_SUB: i32 = 1;
const BINARY_MUL: i32 = 2;
const BINARY_DIV: i32 = 3;
const BINARY_REM: i32 = 4;
const BINARY_MIN: i32 = 5;
const BINARY_MAX: i32 = 6;

const SCALAR_ADD: i32 = 0;
const SCALAR_SUB: i32 = 1;
const SCALAR_MUL: i32 = 2;
const SCALAR_DIV: i32 = 3;
const SCALAR_CLAMP: i32 = 4;
const SCALAR_LEAKY_RELU: i32 = 5;
const SCALAR_ELU: i32 = 6;
const SCALAR_POWF: i32 = 7;

const CMP_EQ: i32 = 0;
const CMP_NE: i32 = 1;
const CMP_LT: i32 = 2;
const CMP_LE: i32 = 3;
const CMP_GT: i32 = 4;
const CMP_GE: i32 = 5;

const PRED_IS_NAN: i32 = 0;
const PRED_IS_FINITE: i32 = 1;

const REDUCE_SUM: i32 = 0;
const REDUCE_PROD: i32 = 1;
const REDUCE_MAX: i32 = 2;

const MAX_RANK: usize = 8;

/// Compile-time kernel-name lookup for the dtype-dependent `gather` kernel.
trait CudaKernel {
    const GATHER: &'static str;
}

impl CudaKernel for f32 {
    const GATHER: &'static str = "gather_f32";
}
impl CudaKernel for f64 {
    const GATHER: &'static str = "gather_f64";
}
impl CudaKernel for bool {
    const GATHER: &'static str = "gather_bool";
}

/// The float types this backend supports, with every bound its helpers need.
trait CudaFloat: Numeric + DeviceRepr + ValidAsZeroBits + CudaKernel {}
impl CudaFloat for f32 {}
impl CudaFloat for f64 {}

/// The CUDA backend. Zero-sized; all state lives in the buffers and the
/// process-wide kernel cache.
#[derive(Debug)]
pub struct Cuda;

impl Cuda {
    /// Opens the default CUDA device (ordinal 0).
    ///
    /// Returns an error if no CUDA device is available or the driver cannot be
    /// initialized. Pass the returned [`CudaContext`] (or a clone of it) as the
    /// device when constructing tensors and modules.
    pub fn device() -> Result<Arc<CudaContext>, cudarc::driver::DriverError> {
        CudaContext::new(0)
    }
}

impl BackendDevice for Cuda {
    type Device = Arc<CudaContext>;
}

// --- kernel source --------------------------------------------------------

const KERNELS: &str = r#"
#define MAX_RANK 8

struct ReduceMeta {
  unsigned long long dims[MAX_RANK];
  unsigned long long in_strides[MAX_RANK];
  int reduced_mask[MAX_RANK];
  int rank;
};

template <typename T>
__device__ T my_powi(T x, int n) {
  unsigned int p = n < 0 ? (unsigned int)(-(long long)n) : (unsigned int)n;
  T result = T(1);
  T base = x;
  while (p) {
    if (p & 1) result *= base;
    base *= base;
    p >>= 1;
  }
  return n < 0 ? (T(1) / result) : result;
}

extern "C" __global__ void gather_f32(float* out, const float* in, const unsigned long long* offsets, unsigned long long n) {
  unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
  if (i < n) out[i] = in[offsets[i]];
}
extern "C" __global__ void gather_f64(double* out, const double* in, const unsigned long long* offsets, unsigned long long n) {
  unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
  if (i < n) out[i] = in[offsets[i]];
}
extern "C" __global__ void gather_bool(bool* out, const bool* in, const unsigned long long* offsets, unsigned long long n) {
  unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
  if (i < n) out[i] = in[offsets[i]];
}

extern "C" __global__ void unary_f32(float* out, const float* in, unsigned long long n, int op) {
  unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
  if (i >= n) return;
  float x = in[i];
  float y;
  switch (op) {
    case 0: y = -x; break;
    case 1: y = fabsf(x); break;
    case 2: y = isnan(x) ? x : copysignf(1.0f, x); break;
    case 3: y = sqrtf(x); break;
    case 4: y = expf(x); break;
    case 5: y = logf(x); break;
    case 6: y = floorf(x); break;
    case 7: y = ceilf(x); break;
    case 8: y = roundf(x); break;
    case 9: y = tanhf(x); break;
    case 10: y = sinhf(x); break;
    case 11: y = coshf(x); break;
    case 12: y = sinf(x); break;
    case 13: y = cosf(x); break;
    case 14: y = tanf(x); break;
    case 15: y = log2f(x); break;
    case 16: y = log10f(x); break;
    case 17: y = exp2f(x); break;
    case 18: y = 1.0f / x; break;
    case 19: y = log1pf(x); break;
    case 20: y = expm1f(x); break;
    case 21: y = 1.0f / sqrtf(x); break;
    case 22: y = 1.0f / (1.0f + expf(-x)); break;
    case 23: y = fmaxf(x, 0.0f); break;
    case 24: y = x / (1.0f + expf(-x)); break;
    default: y = x; break;
  }
  out[i] = y;
}
extern "C" __global__ void unary_f64(double* out, const double* in, unsigned long long n, int op) {
  unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
  if (i >= n) return;
  double x = in[i];
  double y;
  switch (op) {
    case 0: y = -x; break;
    case 1: y = fabs(x); break;
    case 2: y = isnan(x) ? x : copysign(1.0, x); break;
    case 3: y = sqrt(x); break;
    case 4: y = exp(x); break;
    case 5: y = log(x); break;
    case 6: y = floor(x); break;
    case 7: y = ceil(x); break;
    case 8: y = round(x); break;
    case 9: y = tanh(x); break;
    case 10: y = sinh(x); break;
    case 11: y = cosh(x); break;
    case 12: y = sin(x); break;
    case 13: y = cos(x); break;
    case 14: y = tan(x); break;
    case 15: y = log2(x); break;
    case 16: y = log10(x); break;
    case 17: y = exp2(x); break;
    case 18: y = 1.0 / x; break;
    case 19: y = log1p(x); break;
    case 20: y = expm1(x); break;
    case 21: y = 1.0 / sqrt(x); break;
    case 22: y = 1.0 / (1.0 + exp(-x)); break;
    case 23: y = fmax(x, 0.0); break;
    case 24: y = x / (1.0 + exp(-x)); break;
    default: y = x; break;
  }
  out[i] = y;
}

extern "C" __global__ void binary_f32(float* out, const float* a, const float* b, unsigned long long n, int op) {
  unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
  if (i >= n) return;
  float x = a[i];
  float y = b[i];
  float r;
  switch (op) {
    case 0: r = x + y; break;
    case 1: r = x - y; break;
    case 2: r = x * y; break;
    case 3: r = x / y; break;
    case 4: r = fmodf(x, y); break;
    case 5: r = fminf(x, y); break;
    case 6: r = fmaxf(x, y); break;
    default: r = x; break;
  }
  out[i] = r;
}
extern "C" __global__ void binary_f64(double* out, const double* a, const double* b, unsigned long long n, int op) {
  unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
  if (i >= n) return;
  double x = a[i];
  double y = b[i];
  double r;
  switch (op) {
    case 0: r = x + y; break;
    case 1: r = x - y; break;
    case 2: r = x * y; break;
    case 3: r = x / y; break;
    case 4: r = fmod(x, y); break;
    case 5: r = fmin(x, y); break;
    case 6: r = fmax(x, y); break;
    default: r = x; break;
  }
  out[i] = r;
}

extern "C" __global__ void scalar_f32(float* out, const float* in, unsigned long long n, int op, float s1, float s2) {
  unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
  if (i >= n) return;
  float x = in[i];
  float r;
  switch (op) {
    case 0: r = x + s1; break;
    case 1: r = x - s1; break;
    case 2: r = x * s1; break;
    case 3: r = x / s1; break;
    case 4: r = fminf(fmaxf(x, s1), s2); break;
    case 5: r = (x > 0.0f) ? x : (x * s1); break;
    case 6: r = (x > 0.0f) ? x : (s1 * expm1f(x)); break;
    case 7: r = powf(x, s1); break;
    default: r = x; break;
  }
  out[i] = r;
}
extern "C" __global__ void scalar_f64(double* out, const double* in, unsigned long long n, int op, double s1, double s2) {
  unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
  if (i >= n) return;
  double x = in[i];
  double r;
  switch (op) {
    case 0: r = x + s1; break;
    case 1: r = x - s1; break;
    case 2: r = x * s1; break;
    case 3: r = x / s1; break;
    case 4: r = fmin(fmax(x, s1), s2); break;
    case 5: r = (x > 0.0) ? x : (x * s1); break;
    case 6: r = (x > 0.0) ? x : (s1 * expm1(x)); break;
    case 7: r = pow(x, s1); break;
    default: r = x; break;
  }
  out[i] = r;
}

extern "C" __global__ void powi_f32(float* out, const float* in, unsigned long long n, int exp) {
  unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
  if (i >= n) return;
  out[i] = my_powi<float>(in[i], exp);
}
extern "C" __global__ void powi_f64(double* out, const double* in, unsigned long long n, int exp) {
  unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
  if (i >= n) return;
  out[i] = my_powi<double>(in[i], exp);
}

extern "C" __global__ void binary_inplace_f32(float* a, const float* b, unsigned long long n, int op) {
  unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
  if (i >= n) return;
  float x = a[i];
  float y = b[i];
  float r;
  switch (op) {
    case 0: r = x + y; break;
    case 1: r = x - y; break;
    case 2: r = x * y; break;
    case 3: r = x / y; break;
    case 4: r = fmodf(x, y); break;
    default: r = x; break;
  }
  a[i] = r;
}
extern "C" __global__ void binary_inplace_f64(double* a, const double* b, unsigned long long n, int op) {
  unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
  if (i >= n) return;
  double x = a[i];
  double y = b[i];
  double r;
  switch (op) {
    case 0: r = x + y; break;
    case 1: r = x - y; break;
    case 2: r = x * y; break;
    case 3: r = x / y; break;
    case 4: r = fmod(x, y); break;
    default: r = x; break;
  }
  a[i] = r;
}

extern "C" __global__ void scalar_inplace_f32(float* a, unsigned long long n, int op, float s1) {
  unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
  if (i >= n) return;
  float x = a[i];
  float r;
  switch (op) {
    case 0: r = x + s1; break;
    case 1: r = x - s1; break;
    case 2: r = x * s1; break;
    case 3: r = x / s1; break;
    default: r = x; break;
  }
  a[i] = r;
}
extern "C" __global__ void scalar_inplace_f64(double* a, unsigned long long n, int op, double s1) {
  unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
  if (i >= n) return;
  double x = a[i];
  double r;
  switch (op) {
    case 0: r = x + s1; break;
    case 1: r = x - s1; break;
    case 2: r = x * s1; break;
    case 3: r = x / s1; break;
    default: r = x; break;
  }
  a[i] = r;
}

extern "C" __global__ void reduce_f32(float* out, const float* in, ReduceMeta meta, unsigned long long n_out, int op, float scale) {
  unsigned long long o = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
  if (o >= n_out) return;
  unsigned long long tmp = o;
  unsigned long long base = 0;
  for (int a = meta.rank - 1; a >= 0; a--) {
    if (meta.reduced_mask[a]) continue;
    unsigned long long c = tmp % meta.dims[a];
    base += c * meta.in_strides[a];
    tmp /= meta.dims[a];
  }
  unsigned long long K = 1;
  for (int a = 0; a < meta.rank; a++) if (meta.reduced_mask[a]) K *= meta.dims[a];
  float acc = (op == 1) ? 1.0f : (op == 2) ? -__int_as_float(0x7f800000) : 0.0f;
  for (unsigned long long r = 0; r < K; r++) {
    unsigned long long rr = r;
    unsigned long long idx = base;
    for (int a = meta.rank - 1; a >= 0; a--) {
      if (meta.reduced_mask[a]) {
        unsigned long long c = rr % meta.dims[a];
        idx += c * meta.in_strides[a];
        rr /= meta.dims[a];
      }
    }
    float v = in[idx];
    if (op == 0) acc += v;
    else if (op == 1) acc *= v;
    else acc = fmaxf(acc, v);
  }
  out[o] = acc * scale;
}
extern "C" __global__ void reduce_f64(double* out, const double* in, ReduceMeta meta, unsigned long long n_out, int op, double scale) {
  unsigned long long o = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
  if (o >= n_out) return;
  unsigned long long tmp = o;
  unsigned long long base = 0;
  for (int a = meta.rank - 1; a >= 0; a--) {
    if (meta.reduced_mask[a]) continue;
    unsigned long long c = tmp % meta.dims[a];
    base += c * meta.in_strides[a];
    tmp /= meta.dims[a];
  }
  unsigned long long K = 1;
  for (int a = 0; a < meta.rank; a++) if (meta.reduced_mask[a]) K *= meta.dims[a];
  double acc = (op == 1) ? 1.0 : (op == 2) ? -__longlong_as_double(0x7ff0000000000000LL) : 0.0;
  for (unsigned long long r = 0; r < K; r++) {
    unsigned long long rr = r;
    unsigned long long idx = base;
    for (int a = meta.rank - 1; a >= 0; a--) {
      if (meta.reduced_mask[a]) {
        unsigned long long c = rr % meta.dims[a];
        idx += c * meta.in_strides[a];
        rr /= meta.dims[a];
      }
    }
    double v = in[idx];
    if (op == 0) acc += v;
    else if (op == 1) acc *= v;
    else acc = fmax(acc, v);
  }
  out[o] = acc * scale;
}

extern "C" __global__ void select_f32(float* out, const bool* cond, const float* a, const float* b, unsigned long long n) {
  unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
  if (i >= n) return;
  out[i] = cond[i] ? a[i] : b[i];
}
extern "C" __global__ void select_f64(double* out, const bool* cond, const double* a, const double* b, unsigned long long n) {
  unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
  if (i >= n) return;
  out[i] = cond[i] ? a[i] : b[i];
}

extern "C" __global__ void cmp_f32(bool* out, const float* a, const float* b, unsigned long long n, int op) {
  unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
  if (i >= n) return;
  float x = a[i];
  float y = b[i];
  bool r;
  switch (op) {
    case 0: r = (x == y); break;
    case 1: r = (x != y); break;
    case 2: r = (x < y); break;
    case 3: r = (x <= y); break;
    case 4: r = (x > y); break;
    case 5: r = (x >= y); break;
    default: r = false; break;
  }
  out[i] = r;
}
extern "C" __global__ void cmp_f64(bool* out, const double* a, const double* b, unsigned long long n, int op) {
  unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
  if (i >= n) return;
  double x = a[i];
  double y = b[i];
  bool r;
  switch (op) {
    case 0: r = (x == y); break;
    case 1: r = (x != y); break;
    case 2: r = (x < y); break;
    case 3: r = (x <= y); break;
    case 4: r = (x > y); break;
    case 5: r = (x >= y); break;
    default: r = false; break;
  }
  out[i] = r;
}

extern "C" __global__ void pred_f32(bool* out, const float* in, unsigned long long n, int op) {
  unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
  if (i >= n) return;
  out[i] = (op == 0) ? isnan(in[i]) : isfinite(in[i]);
}
extern "C" __global__ void pred_f64(bool* out, const double* in, unsigned long long n, int op) {
  unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
  if (i >= n) return;
  out[i] = (op == 0) ? isnan(in[i]) : isfinite(in[i]);
}

extern "C" __global__ void cast_f32_to_f64(double* out, const float* in, unsigned long long n) {
  unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
  if (i < n) out[i] = (double)in[i];
}
extern "C" __global__ void cast_f64_to_f32(float* out, const double* in, unsigned long long n) {
  unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
  if (i < n) out[i] = (float)in[i];
}
extern "C" __global__ void cast_bool_to_f32(float* out, const bool* in, unsigned long long n) {
  unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
  if (i < n) out[i] = in[i] ? 1.0f : 0.0f;
}
extern "C" __global__ void cast_bool_to_f64(double* out, const bool* in, unsigned long long n) {
  unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
  if (i < n) out[i] = in[i] ? 1.0 : 0.0;
}
"#;

// --- kernel caching -------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct ReduceMeta {
    dims: [u64; MAX_RANK],
    in_strides: [u64; MAX_RANK],
    reduced_mask: [i32; MAX_RANK],
    rank: i32,
}

// SAFETY: `ReduceMeta` is `repr(C)` of only fixed-width POD fields and is
// passed to CUDA kernels by value, matching the `ReduceMeta` struct in
// `KERNELS` bit-for-bit.
unsafe impl DeviceRepr for ReduceMeta {}

struct ModuleCache {
    module: Arc<CudaModule>,
    funcs: HashMap<&'static str, CudaFunction>,
}

fn ptx() -> &'static Ptx {
    static PTX: OnceLock<Ptx> = OnceLock::new();
    PTX.get_or_init(|| compile_ptx(KERNELS).expect("failed to compile CUDA kernels"))
}

fn caches() -> &'static Mutex<HashMap<usize, ModuleCache>> {
    static CACHE: OnceLock<Mutex<HashMap<usize, ModuleCache>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn get_func(stream: &CudaStream, name: &'static str) -> CudaFunction {
    let ctx = stream.context();
    let key = Arc::as_ptr(ctx) as usize;
    let mut guard = caches().lock().unwrap();
    let entry = guard.entry(key).or_insert_with(|| {
        let module = ctx
            .load_module(ptx().clone())
            .expect("failed to load module");
        ModuleCache {
            module,
            funcs: HashMap::new(),
        }
    });
    if let Some(f) = entry.funcs.get(name) {
        return f.clone();
    }
    let f = entry
        .module
        .load_function(name)
        .unwrap_or_else(|_| panic!("failed to load kernel {name}"));
    entry.funcs.insert(name, f.clone());
    f
}

/// A single cached non-blocking stream per device, used for all allocations and
/// launches.
///
/// We deliberately avoid the legacy default (NULL) stream: `cuMemFreeAsync` on
/// the NULL stream does not return freed blocks to the memory pool, so every
/// temporary buffer would leak until the device runs out of memory. A
/// non-blocking stream lets the async allocator reclaim freed blocks lazily.
fn stream(ctx: &Arc<CudaContext>) -> Arc<CudaStream> {
    static STREAMS: OnceLock<Mutex<HashMap<usize, Arc<CudaStream>>>> = OnceLock::new();
    let key = Arc::as_ptr(ctx) as usize;
    let mut guard = STREAMS
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .unwrap();
    guard
        .entry(key)
        .or_insert_with(|| ctx.new_stream().expect("failed to create stream"))
        .clone()
}

fn blas_caches() -> &'static Mutex<HashMap<usize, CudaBlas>> {
    static CACHE: OnceLock<Mutex<HashMap<usize, CudaBlas>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

// --- primitives -----------------------------------------------------------

/// Gathers a (possibly non-contiguous) view into a fresh contiguous buffer.
fn gather<T>(inp: &CudaSlice<T>, layout: &Layout) -> CudaSlice<T>
where
    T: DeviceRepr + ValidAsZeroBits + CudaKernel,
{
    let stream = inp.stream().clone();
    let n = layout.size();
    let mut out = stream.alloc_zeros::<T>(n).expect("alloc");
    if n == 0 {
        return out;
    }
    let offsets: Vec<u64> = layout.offsets().map(|i| i as u64).collect();
    let offsets_dev = stream.clone_htod(&offsets).expect("htod offsets");
    let f = get_func(&stream, T::GATHER);
    let n64 = n as u64;
    unsafe {
        stream
            .launch_builder(&f)
            .arg(&mut out)
            .arg(inp)
            .arg(&offsets_dev)
            .arg(&n64)
            .launch(LaunchConfig::for_num_elems(n as u32))
    }
    .expect("launch gather");
    // The host `offsets` buffer is borrowed by the async copy above; wait for it
    // to finish before it goes out of scope.
    stream.synchronize().expect("synchronize");
    out
}

fn unary_kernel<T>(
    inp: &CudaSlice<T>,
    layout: &Layout,
    kname: &'static str,
    op: i32,
) -> CudaSlice<T>
where
    T: CudaFloat,
{
    let stream = inp.stream().clone();
    let n = layout.size();
    let mut out = stream.alloc_zeros::<T>(n).expect("alloc");
    if n == 0 {
        return out;
    }
    let owned = if layout.is_contiguous() {
        None
    } else {
        Some(gather(inp, layout))
    };
    let input = owned.as_ref().unwrap_or(inp);
    let f = get_func(&stream, kname);
    let n64 = n as u64;
    unsafe {
        stream
            .launch_builder(&f)
            .arg(&mut out)
            .arg(input)
            .arg(&n64)
            .arg(&op)
            .launch(LaunchConfig::for_num_elems(n as u32))
    }
    .expect("launch unary");
    drop(owned);
    out
}

fn binary_kernel<T>(
    a: &CudaSlice<T>,
    al: &Layout,
    b: &CudaSlice<T>,
    bl: &Layout,
    kname: &'static str,
    op: i32,
) -> CudaSlice<T>
where
    T: CudaFloat,
{
    let stream = a.stream().clone();
    let n = al.size();
    let mut out = stream.alloc_zeros::<T>(n).expect("alloc");
    if n == 0 {
        return out;
    }
    let a_owned = if al.is_contiguous() {
        None
    } else {
        Some(gather(a, al))
    };
    let a_in = a_owned.as_ref().unwrap_or(a);
    let b_owned = if bl.is_contiguous() {
        None
    } else {
        Some(gather(b, bl))
    };
    let b_in = b_owned.as_ref().unwrap_or(b);
    let f = get_func(&stream, kname);
    let n64 = n as u64;
    unsafe {
        stream
            .launch_builder(&f)
            .arg(&mut out)
            .arg(a_in)
            .arg(b_in)
            .arg(&n64)
            .arg(&op)
            .launch(LaunchConfig::for_num_elems(n as u32))
    }
    .expect("launch binary");
    drop(a_owned);
    drop(b_owned);
    out
}

fn scalar_kernel<T>(
    inp: &CudaSlice<T>,
    layout: &Layout,
    kname: &'static str,
    op: i32,
    s1: T,
    s2: T,
) -> CudaSlice<T>
where
    T: CudaFloat,
{
    let stream = inp.stream().clone();
    let n = layout.size();
    let mut out = stream.alloc_zeros::<T>(n).expect("alloc");
    if n == 0 {
        return out;
    }
    let owned = if layout.is_contiguous() {
        None
    } else {
        Some(gather(inp, layout))
    };
    let input = owned.as_ref().unwrap_or(inp);
    let f = get_func(&stream, kname);
    let n64 = n as u64;
    unsafe {
        stream
            .launch_builder(&f)
            .arg(&mut out)
            .arg(input)
            .arg(&n64)
            .arg(&op)
            .arg(&s1)
            .arg(&s2)
            .launch(LaunchConfig::for_num_elems(n as u32))
    }
    .expect("launch scalar");
    drop(owned);
    out
}

fn powi_kernel<T>(
    inp: &CudaSlice<T>,
    layout: &Layout,
    kname: &'static str,
    exp: i32,
) -> CudaSlice<T>
where
    T: CudaFloat,
{
    let stream = inp.stream().clone();
    let n = layout.size();
    let mut out = stream.alloc_zeros::<T>(n).expect("alloc");
    if n == 0 {
        return out;
    }
    let owned = if layout.is_contiguous() {
        None
    } else {
        Some(gather(inp, layout))
    };
    let input = owned.as_ref().unwrap_or(inp);
    let f = get_func(&stream, kname);
    let n64 = n as u64;
    unsafe {
        stream
            .launch_builder(&f)
            .arg(&mut out)
            .arg(input)
            .arg(&n64)
            .arg(&exp)
            .launch(LaunchConfig::for_num_elems(n as u32))
    }
    .expect("launch powi");
    drop(owned);
    out
}

fn reduce_kernel<T>(
    inp: &CudaSlice<T>,
    layout: &Layout,
    axes: &[usize],
    kname: &'static str,
    op: i32,
    scale: T,
) -> CudaSlice<T>
where
    T: CudaFloat,
{
    let stream = inp.stream().clone();
    let owned = if layout.is_contiguous() {
        None
    } else {
        Some(gather(inp, layout))
    };
    let input = owned.as_ref().unwrap_or(inp);
    let dims = layout.shape().dims();
    let rank = dims.len();
    assert!(rank <= MAX_RANK, "rank {rank} exceeds MAX_RANK");

    let mut strides = vec![1usize; rank];
    for i in (0..rank).rev().skip(1) {
        strides[i] = strides[i + 1] * dims[i + 1];
    }

    let mut meta = ReduceMeta::default();
    for i in 0..rank {
        meta.dims[i] = dims[i] as u64;
        meta.in_strides[i] = strides[i] as u64;
        meta.reduced_mask[i] = i32::from(axes.contains(&i));
    }
    meta.rank = rank as i32;

    let n_out: usize = dims
        .iter()
        .enumerate()
        .filter(|(i, _)| !axes.contains(i))
        .map(|(_, &d)| d)
        .product();
    let mut out = stream.alloc_zeros::<T>(n_out).expect("alloc");
    if n_out == 0 {
        return out;
    }
    let f = get_func(&stream, kname);
    let n64 = n_out as u64;
    unsafe {
        stream
            .launch_builder(&f)
            .arg(&mut out)
            .arg(input)
            .arg(&meta)
            .arg(&n64)
            .arg(&op)
            .arg(&scale)
            .launch(LaunchConfig::for_num_elems(n_out as u32))
    }
    .expect("launch reduce");
    drop(owned);
    out
}

fn select_kernel<T>(
    cond: &CudaSlice<bool>,
    cl: &Layout,
    a: &CudaSlice<T>,
    al: &Layout,
    b: &CudaSlice<T>,
    bl: &Layout,
    kname: &'static str,
) -> CudaSlice<T>
where
    T: CudaFloat,
{
    let stream = a.stream().clone();
    let n = al.size();
    let mut out = stream.alloc_zeros::<T>(n).expect("alloc");
    if n == 0 {
        return out;
    }
    let c_owned = if cl.is_contiguous() {
        None
    } else {
        Some(gather(cond, cl))
    };
    let c_in = c_owned.as_ref().unwrap_or(cond);
    let a_owned = if al.is_contiguous() {
        None
    } else {
        Some(gather(a, al))
    };
    let a_in = a_owned.as_ref().unwrap_or(a);
    let b_owned = if bl.is_contiguous() {
        None
    } else {
        Some(gather(b, bl))
    };
    let b_in = b_owned.as_ref().unwrap_or(b);
    let f = get_func(&stream, kname);
    let n64 = n as u64;
    unsafe {
        stream
            .launch_builder(&f)
            .arg(&mut out)
            .arg(c_in)
            .arg(a_in)
            .arg(b_in)
            .arg(&n64)
            .launch(LaunchConfig::for_num_elems(n as u32))
    }
    .expect("launch select");
    drop(c_owned);
    drop(a_owned);
    drop(b_owned);
    out
}

fn cmp_kernel<T>(
    a: &CudaSlice<T>,
    al: &Layout,
    b: &CudaSlice<T>,
    bl: &Layout,
    kname: &'static str,
    op: i32,
) -> CudaSlice<bool>
where
    T: CudaFloat,
{
    let stream = a.stream().clone();
    let n = al.size();
    let mut out = stream.alloc_zeros::<bool>(n).expect("alloc");
    if n == 0 {
        return out;
    }
    let a_owned = if al.is_contiguous() {
        None
    } else {
        Some(gather(a, al))
    };
    let a_in = a_owned.as_ref().unwrap_or(a);
    let b_owned = if bl.is_contiguous() {
        None
    } else {
        Some(gather(b, bl))
    };
    let b_in = b_owned.as_ref().unwrap_or(b);
    let f = get_func(&stream, kname);
    let n64 = n as u64;
    unsafe {
        stream
            .launch_builder(&f)
            .arg(&mut out)
            .arg(a_in)
            .arg(b_in)
            .arg(&n64)
            .arg(&op)
            .launch(LaunchConfig::for_num_elems(n as u32))
    }
    .expect("launch cmp");
    drop(a_owned);
    drop(b_owned);
    out
}

fn pred_kernel<T>(
    inp: &CudaSlice<T>,
    layout: &Layout,
    kname: &'static str,
    op: i32,
) -> CudaSlice<bool>
where
    T: CudaFloat,
{
    let stream = inp.stream().clone();
    let n = layout.size();
    let mut out = stream.alloc_zeros::<bool>(n).expect("alloc");
    if n == 0 {
        return out;
    }
    let owned = if layout.is_contiguous() {
        None
    } else {
        Some(gather(inp, layout))
    };
    let input = owned.as_ref().unwrap_or(inp);
    let f = get_func(&stream, kname);
    let n64 = n as u64;
    unsafe {
        stream
            .launch_builder(&f)
            .arg(&mut out)
            .arg(input)
            .arg(&n64)
            .arg(&op)
            .launch(LaunchConfig::for_num_elems(n as u32))
    }
    .expect("launch pred");
    drop(owned);
    out
}

fn inplace_binary_kernel<T>(
    a: &mut CudaSlice<T>,
    b: &CudaSlice<T>,
    bl: &Layout,
    kname: &'static str,
    op: i32,
) where
    T: CudaFloat,
{
    let n = a.len();
    if n == 0 {
        return;
    }
    let stream = a.stream().clone();
    let b_owned = if bl.is_contiguous() {
        None
    } else {
        Some(gather(b, bl))
    };
    let b_in = b_owned.as_ref().unwrap_or(b);
    let f = get_func(&stream, kname);
    let n64 = n as u64;
    unsafe {
        stream
            .launch_builder(&f)
            .arg(a)
            .arg(b_in)
            .arg(&n64)
            .arg(&op)
            .launch(LaunchConfig::for_num_elems(n as u32))
    }
    .expect("launch inplace binary");
    drop(b_owned);
}

fn inplace_scalar_kernel<T>(a: &mut CudaSlice<T>, kname: &'static str, op: i32, s1: T)
where
    T: CudaFloat,
{
    let n = a.len();
    if n == 0 {
        return;
    }
    let stream = a.stream().clone();
    let f = get_func(&stream, kname);
    let n64 = n as u64;
    unsafe {
        stream
            .launch_builder(&f)
            .arg(a)
            .arg(&n64)
            .arg(&op)
            .arg(&s1)
            .launch(LaunchConfig::for_num_elems(n as u32))
    }
    .expect("launch inplace scalar");
}

fn matmul_impl<T>(a: &CudaSlice<T>, al: &Layout, b: &CudaSlice<T>, bl: &Layout) -> CudaSlice<T>
where
    T: CudaFloat,
    CudaBlas: Gemm<T>,
{
    let stream = a.stream().clone();
    let ad = al.shape().dims();
    let bd = bl.shape().dims();
    let rank = ad.len();
    let m = ad[rank - 2] as i32;
    let k = ad[rank - 1] as i32;
    let n = bd[rank - 1] as i32;
    let batch: i32 = ad[..rank - 2].iter().product::<usize>() as i32;

    let a_owned = if al.is_contiguous() {
        None
    } else {
        Some(gather(a, al))
    };
    let a_in = a_owned.as_ref().unwrap_or(a);
    let b_owned = if bl.is_contiguous() {
        None
    } else {
        Some(gather(b, bl))
    };
    let b_in = b_owned.as_ref().unwrap_or(b);

    let out_len = (m * n * batch) as usize;
    let mut out = stream.alloc_zeros::<T>(out_len).expect("alloc");
    if out_len == 0 {
        return out;
    }

    let cfg = GemmConfig {
        transa: cublasOperation_t::CUBLAS_OP_N,
        transb: cublasOperation_t::CUBLAS_OP_N,
        m: n,
        n: m,
        k,
        alpha: T::ONE,
        lda: n,
        ldb: k,
        beta: T::ZERO,
        ldc: n,
    };

    {
        let key = Arc::as_ptr(stream.context()) as usize;
        let mut guard = blas_caches().lock().unwrap();
        let blas = guard
            .entry(key)
            .or_insert_with(|| CudaBlas::new(stream.clone()).expect("cublas"));
        unsafe {
            if batch == 1 {
                blas.gemm(cfg, b_in, a_in, &mut out).expect("gemm");
            } else {
                let batched = StridedBatchedConfig {
                    gemm: cfg,
                    batch_size: batch,
                    stride_a: (k * n) as i64,
                    stride_b: (m * k) as i64,
                    stride_c: (m * n) as i64,
                };
                blas.gemm_strided_batched(batched, b_in, a_in, &mut out)
                    .expect("gemm batched");
            }
        }
    }

    drop(a_owned);
    drop(b_owned);
    out
}

// --- Backend<T> -----------------------------------------------------------

macro_rules! impl_backend {
    ($t:ty) => {
        impl Backend<$t> for Cuda {
            type Storage = CudaSlice<$t>;

            fn from_slice(data: &[$t], device: &Self::Device) -> <Self as Backend<$t>>::Storage {
                let s = stream(device);
                let out = s.clone_htod(data).expect("htod");
                s.synchronize().expect("synchronize");
                out
            }

            fn full(
                value: $t,
                len: usize,
                device: &Self::Device,
            ) -> <Self as Backend<$t>>::Storage {
                let s = stream(device);
                let host = vec![value; len];
                let out = s.clone_htod(&host).expect("htod");
                s.synchronize().expect("synchronize");
                out
            }

            fn to_vec(storage: &<Self as Backend<$t>>::Storage) -> Vec<$t> {
                let stream = storage.stream().clone();
                let v = stream.clone_dtoh(storage).expect("dtoh");
                stream.synchronize().expect("synchronize");
                v
            }

            fn len(storage: &<Self as Backend<$t>>::Storage) -> usize {
                storage.len()
            }

            fn compact(
                storage: &<Self as Backend<$t>>::Storage,
                layout: &Layout,
            ) -> <Self as Backend<$t>>::Storage {
                if layout.is_contiguous() {
                    storage.clone()
                } else {
                    gather(storage, layout)
                }
            }
        }
    };
}

impl_backend!(f32);
impl_backend!(f64);
impl_backend!(bool);

// --- float tiers (f32 + f64) ----------------------------------------------

macro_rules! impl_cuda_float {
    ($t:ty) => {
        impl NumericOps<$t> for Cuda {
            fn add(
                a: &<Self as Backend<$t>>::Storage,
                al: &Layout,
                b: &<Self as Backend<$t>>::Storage,
                bl: &Layout,
            ) -> <Self as Backend<$t>>::Storage {
                binary_kernel(a, al, b, bl, concat!("binary_", stringify!($t)), BINARY_ADD)
            }
            fn sub(
                a: &<Self as Backend<$t>>::Storage,
                al: &Layout,
                b: &<Self as Backend<$t>>::Storage,
                bl: &Layout,
            ) -> <Self as Backend<$t>>::Storage {
                binary_kernel(a, al, b, bl, concat!("binary_", stringify!($t)), BINARY_SUB)
            }
            fn mul(
                a: &<Self as Backend<$t>>::Storage,
                al: &Layout,
                b: &<Self as Backend<$t>>::Storage,
                bl: &Layout,
            ) -> <Self as Backend<$t>>::Storage {
                binary_kernel(a, al, b, bl, concat!("binary_", stringify!($t)), BINARY_MUL)
            }
            fn div(
                a: &<Self as Backend<$t>>::Storage,
                al: &Layout,
                b: &<Self as Backend<$t>>::Storage,
                bl: &Layout,
            ) -> <Self as Backend<$t>>::Storage {
                binary_kernel(a, al, b, bl, concat!("binary_", stringify!($t)), BINARY_DIV)
            }
            fn rem(
                a: &<Self as Backend<$t>>::Storage,
                al: &Layout,
                b: &<Self as Backend<$t>>::Storage,
                bl: &Layout,
            ) -> <Self as Backend<$t>>::Storage {
                binary_kernel(a, al, b, bl, concat!("binary_", stringify!($t)), BINARY_REM)
            }
            fn min(
                a: &<Self as Backend<$t>>::Storage,
                al: &Layout,
                b: &<Self as Backend<$t>>::Storage,
                bl: &Layout,
            ) -> <Self as Backend<$t>>::Storage {
                binary_kernel(a, al, b, bl, concat!("binary_", stringify!($t)), BINARY_MIN)
            }
            fn max(
                a: &<Self as Backend<$t>>::Storage,
                al: &Layout,
                b: &<Self as Backend<$t>>::Storage,
                bl: &Layout,
            ) -> <Self as Backend<$t>>::Storage {
                binary_kernel(a, al, b, bl, concat!("binary_", stringify!($t)), BINARY_MAX)
            }
            fn clamp(
                a: &<Self as Backend<$t>>::Storage,
                al: &Layout,
                lo: $t,
                hi: $t,
            ) -> <Self as Backend<$t>>::Storage {
                scalar_kernel(
                    a,
                    al,
                    concat!("scalar_", stringify!($t)),
                    SCALAR_CLAMP,
                    lo,
                    hi,
                )
            }
            fn add_scalar(
                a: &<Self as Backend<$t>>::Storage,
                al: &Layout,
                s: $t,
            ) -> <Self as Backend<$t>>::Storage {
                scalar_kernel(a, al, concat!("scalar_", stringify!($t)), SCALAR_ADD, s, s)
            }
            fn sub_scalar(
                a: &<Self as Backend<$t>>::Storage,
                al: &Layout,
                s: $t,
            ) -> <Self as Backend<$t>>::Storage {
                scalar_kernel(a, al, concat!("scalar_", stringify!($t)), SCALAR_SUB, s, s)
            }
            fn mul_scalar(
                a: &<Self as Backend<$t>>::Storage,
                al: &Layout,
                s: $t,
            ) -> <Self as Backend<$t>>::Storage {
                scalar_kernel(a, al, concat!("scalar_", stringify!($t)), SCALAR_MUL, s, s)
            }
            fn div_scalar(
                a: &<Self as Backend<$t>>::Storage,
                al: &Layout,
                s: $t,
            ) -> <Self as Backend<$t>>::Storage {
                scalar_kernel(a, al, concat!("scalar_", stringify!($t)), SCALAR_DIV, s, s)
            }
            fn add_inplace(
                a: &mut <Self as Backend<$t>>::Storage,
                b: &<Self as Backend<$t>>::Storage,
                bl: &Layout,
            ) {
                inplace_binary_kernel(
                    a,
                    b,
                    bl,
                    concat!("binary_inplace_", stringify!($t)),
                    BINARY_ADD,
                )
            }
            fn sub_inplace(
                a: &mut <Self as Backend<$t>>::Storage,
                b: &<Self as Backend<$t>>::Storage,
                bl: &Layout,
            ) {
                inplace_binary_kernel(
                    a,
                    b,
                    bl,
                    concat!("binary_inplace_", stringify!($t)),
                    BINARY_SUB,
                )
            }
            fn mul_inplace(
                a: &mut <Self as Backend<$t>>::Storage,
                b: &<Self as Backend<$t>>::Storage,
                bl: &Layout,
            ) {
                inplace_binary_kernel(
                    a,
                    b,
                    bl,
                    concat!("binary_inplace_", stringify!($t)),
                    BINARY_MUL,
                )
            }
            fn div_inplace(
                a: &mut <Self as Backend<$t>>::Storage,
                b: &<Self as Backend<$t>>::Storage,
                bl: &Layout,
            ) {
                inplace_binary_kernel(
                    a,
                    b,
                    bl,
                    concat!("binary_inplace_", stringify!($t)),
                    BINARY_DIV,
                )
            }
            fn rem_inplace(
                a: &mut <Self as Backend<$t>>::Storage,
                b: &<Self as Backend<$t>>::Storage,
                bl: &Layout,
            ) {
                inplace_binary_kernel(
                    a,
                    b,
                    bl,
                    concat!("binary_inplace_", stringify!($t)),
                    BINARY_REM,
                )
            }
            fn add_scalar_inplace(a: &mut <Self as Backend<$t>>::Storage, s: $t) {
                inplace_scalar_kernel(a, concat!("scalar_inplace_", stringify!($t)), SCALAR_ADD, s)
            }
            fn sub_scalar_inplace(a: &mut <Self as Backend<$t>>::Storage, s: $t) {
                inplace_scalar_kernel(a, concat!("scalar_inplace_", stringify!($t)), SCALAR_SUB, s)
            }
            fn mul_scalar_inplace(a: &mut <Self as Backend<$t>>::Storage, s: $t) {
                inplace_scalar_kernel(a, concat!("scalar_inplace_", stringify!($t)), SCALAR_MUL, s)
            }
            fn div_scalar_inplace(a: &mut <Self as Backend<$t>>::Storage, s: $t) {
                inplace_scalar_kernel(a, concat!("scalar_inplace_", stringify!($t)), SCALAR_DIV, s)
            }
            fn sum(
                a: &<Self as Backend<$t>>::Storage,
                al: &Layout,
                axes: &[usize],
            ) -> <Self as Backend<$t>>::Storage {
                reduce_kernel(
                    a,
                    al,
                    axes,
                    concat!("reduce_", stringify!($t)),
                    REDUCE_SUM,
                    <$t>::ONE,
                )
            }
            fn prod(
                a: &<Self as Backend<$t>>::Storage,
                al: &Layout,
                axes: &[usize],
            ) -> <Self as Backend<$t>>::Storage {
                reduce_kernel(
                    a,
                    al,
                    axes,
                    concat!("reduce_", stringify!($t)),
                    REDUCE_PROD,
                    <$t>::ONE,
                )
            }
            fn matmul(
                a: &<Self as Backend<$t>>::Storage,
                al: &Layout,
                b: &<Self as Backend<$t>>::Storage,
                bl: &Layout,
            ) -> <Self as Backend<$t>>::Storage {
                matmul_impl(a, al, b, bl)
            }
        }

        impl SignedOps<$t> for Cuda {
            fn neg(
                a: &<Self as Backend<$t>>::Storage,
                al: &Layout,
            ) -> <Self as Backend<$t>>::Storage {
                unary_kernel(a, al, concat!("unary_", stringify!($t)), UNARY_NEG)
            }
            fn abs(
                a: &<Self as Backend<$t>>::Storage,
                al: &Layout,
            ) -> <Self as Backend<$t>>::Storage {
                unary_kernel(a, al, concat!("unary_", stringify!($t)), UNARY_ABS)
            }
            fn signum(
                a: &<Self as Backend<$t>>::Storage,
                al: &Layout,
            ) -> <Self as Backend<$t>>::Storage {
                unary_kernel(a, al, concat!("unary_", stringify!($t)), UNARY_SIGNUM)
            }
        }

        impl FloatOps<$t> for Cuda {
            fn sqrt(
                a: &<Self as Backend<$t>>::Storage,
                al: &Layout,
            ) -> <Self as Backend<$t>>::Storage {
                unary_kernel(a, al, concat!("unary_", stringify!($t)), UNARY_SQRT)
            }
            fn exp(
                a: &<Self as Backend<$t>>::Storage,
                al: &Layout,
            ) -> <Self as Backend<$t>>::Storage {
                unary_kernel(a, al, concat!("unary_", stringify!($t)), UNARY_EXP)
            }
            fn ln(
                a: &<Self as Backend<$t>>::Storage,
                al: &Layout,
            ) -> <Self as Backend<$t>>::Storage {
                unary_kernel(a, al, concat!("unary_", stringify!($t)), UNARY_LN)
            }
            fn powi(
                a: &<Self as Backend<$t>>::Storage,
                al: &Layout,
                n: i32,
            ) -> <Self as Backend<$t>>::Storage {
                powi_kernel(a, al, concat!("powi_", stringify!($t)), n)
            }
            fn powf(
                a: &<Self as Backend<$t>>::Storage,
                al: &Layout,
                n: $t,
            ) -> <Self as Backend<$t>>::Storage {
                scalar_kernel(a, al, concat!("scalar_", stringify!($t)), SCALAR_POWF, n, n)
            }
            fn floor(
                a: &<Self as Backend<$t>>::Storage,
                al: &Layout,
            ) -> <Self as Backend<$t>>::Storage {
                unary_kernel(a, al, concat!("unary_", stringify!($t)), UNARY_FLOOR)
            }
            fn ceil(
                a: &<Self as Backend<$t>>::Storage,
                al: &Layout,
            ) -> <Self as Backend<$t>>::Storage {
                unary_kernel(a, al, concat!("unary_", stringify!($t)), UNARY_CEIL)
            }
            fn round(
                a: &<Self as Backend<$t>>::Storage,
                al: &Layout,
            ) -> <Self as Backend<$t>>::Storage {
                unary_kernel(a, al, concat!("unary_", stringify!($t)), UNARY_ROUND)
            }
            fn tanh(
                a: &<Self as Backend<$t>>::Storage,
                al: &Layout,
            ) -> <Self as Backend<$t>>::Storage {
                unary_kernel(a, al, concat!("unary_", stringify!($t)), UNARY_TANH)
            }
            fn sinh(
                a: &<Self as Backend<$t>>::Storage,
                al: &Layout,
            ) -> <Self as Backend<$t>>::Storage {
                unary_kernel(a, al, concat!("unary_", stringify!($t)), UNARY_SINH)
            }
            fn cosh(
                a: &<Self as Backend<$t>>::Storage,
                al: &Layout,
            ) -> <Self as Backend<$t>>::Storage {
                unary_kernel(a, al, concat!("unary_", stringify!($t)), UNARY_COSH)
            }
            fn sin(
                a: &<Self as Backend<$t>>::Storage,
                al: &Layout,
            ) -> <Self as Backend<$t>>::Storage {
                unary_kernel(a, al, concat!("unary_", stringify!($t)), UNARY_SIN)
            }
            fn cos(
                a: &<Self as Backend<$t>>::Storage,
                al: &Layout,
            ) -> <Self as Backend<$t>>::Storage {
                unary_kernel(a, al, concat!("unary_", stringify!($t)), UNARY_COS)
            }
            fn tan(
                a: &<Self as Backend<$t>>::Storage,
                al: &Layout,
            ) -> <Self as Backend<$t>>::Storage {
                unary_kernel(a, al, concat!("unary_", stringify!($t)), UNARY_TAN)
            }
            fn log2(
                a: &<Self as Backend<$t>>::Storage,
                al: &Layout,
            ) -> <Self as Backend<$t>>::Storage {
                unary_kernel(a, al, concat!("unary_", stringify!($t)), UNARY_LOG2)
            }
            fn log10(
                a: &<Self as Backend<$t>>::Storage,
                al: &Layout,
            ) -> <Self as Backend<$t>>::Storage {
                unary_kernel(a, al, concat!("unary_", stringify!($t)), UNARY_LOG10)
            }
            fn exp2(
                a: &<Self as Backend<$t>>::Storage,
                al: &Layout,
            ) -> <Self as Backend<$t>>::Storage {
                unary_kernel(a, al, concat!("unary_", stringify!($t)), UNARY_EXP2)
            }
            fn recip(
                a: &<Self as Backend<$t>>::Storage,
                al: &Layout,
            ) -> <Self as Backend<$t>>::Storage {
                unary_kernel(a, al, concat!("unary_", stringify!($t)), UNARY_RECIP)
            }
            fn ln_1p(
                a: &<Self as Backend<$t>>::Storage,
                al: &Layout,
            ) -> <Self as Backend<$t>>::Storage {
                unary_kernel(a, al, concat!("unary_", stringify!($t)), UNARY_LN1P)
            }
            fn exp_m1(
                a: &<Self as Backend<$t>>::Storage,
                al: &Layout,
            ) -> <Self as Backend<$t>>::Storage {
                unary_kernel(a, al, concat!("unary_", stringify!($t)), UNARY_EXPM1)
            }
            fn rsqrt(
                a: &<Self as Backend<$t>>::Storage,
                al: &Layout,
            ) -> <Self as Backend<$t>>::Storage {
                unary_kernel(a, al, concat!("unary_", stringify!($t)), UNARY_RSQRT)
            }
            fn sigmoid(
                a: &<Self as Backend<$t>>::Storage,
                al: &Layout,
            ) -> <Self as Backend<$t>>::Storage {
                unary_kernel(a, al, concat!("unary_", stringify!($t)), UNARY_SIGMOID)
            }
            fn relu(
                a: &<Self as Backend<$t>>::Storage,
                al: &Layout,
            ) -> <Self as Backend<$t>>::Storage {
                unary_kernel(a, al, concat!("unary_", stringify!($t)), UNARY_RELU)
            }
            fn silu(
                a: &<Self as Backend<$t>>::Storage,
                al: &Layout,
            ) -> <Self as Backend<$t>>::Storage {
                unary_kernel(a, al, concat!("unary_", stringify!($t)), UNARY_SILU)
            }
            fn leaky_relu(
                a: &<Self as Backend<$t>>::Storage,
                al: &Layout,
                alpha: $t,
            ) -> <Self as Backend<$t>>::Storage {
                scalar_kernel(
                    a,
                    al,
                    concat!("scalar_", stringify!($t)),
                    SCALAR_LEAKY_RELU,
                    alpha,
                    alpha,
                )
            }
            fn elu(
                a: &<Self as Backend<$t>>::Storage,
                al: &Layout,
                alpha: $t,
            ) -> <Self as Backend<$t>>::Storage {
                scalar_kernel(
                    a,
                    al,
                    concat!("scalar_", stringify!($t)),
                    SCALAR_ELU,
                    alpha,
                    alpha,
                )
            }
            fn amax(
                a: &<Self as Backend<$t>>::Storage,
                al: &Layout,
                axes: &[usize],
            ) -> <Self as Backend<$t>>::Storage {
                reduce_kernel(
                    a,
                    al,
                    axes,
                    concat!("reduce_", stringify!($t)),
                    REDUCE_MAX,
                    <$t>::ONE,
                )
            }
            fn mean(
                a: &<Self as Backend<$t>>::Storage,
                al: &Layout,
                axes: &[usize],
            ) -> <Self as Backend<$t>>::Storage {
                let dims = al.shape().dims();
                let count: usize = axes.iter().map(|&ax| dims[ax]).product();
                let scale = <$t>::ONE / <$t as Numeric>::from_usize(count);
                reduce_kernel(
                    a,
                    al,
                    axes,
                    concat!("reduce_", stringify!($t)),
                    REDUCE_SUM,
                    scale,
                )
            }
        }

        impl EqOps<$t> for Cuda {
            fn eq(
                a: &<Self as Backend<$t>>::Storage,
                al: &Layout,
                b: &<Self as Backend<$t>>::Storage,
                bl: &Layout,
            ) -> <Self as Backend<bool>>::Storage {
                cmp_kernel(a, al, b, bl, concat!("cmp_", stringify!($t)), CMP_EQ)
            }
            fn ne(
                a: &<Self as Backend<$t>>::Storage,
                al: &Layout,
                b: &<Self as Backend<$t>>::Storage,
                bl: &Layout,
            ) -> <Self as Backend<bool>>::Storage {
                cmp_kernel(a, al, b, bl, concat!("cmp_", stringify!($t)), CMP_NE)
            }
        }

        impl OrdOps<$t> for Cuda {
            fn lt(
                a: &<Self as Backend<$t>>::Storage,
                al: &Layout,
                b: &<Self as Backend<$t>>::Storage,
                bl: &Layout,
            ) -> <Self as Backend<bool>>::Storage {
                cmp_kernel(a, al, b, bl, concat!("cmp_", stringify!($t)), CMP_LT)
            }
            fn le(
                a: &<Self as Backend<$t>>::Storage,
                al: &Layout,
                b: &<Self as Backend<$t>>::Storage,
                bl: &Layout,
            ) -> <Self as Backend<bool>>::Storage {
                cmp_kernel(a, al, b, bl, concat!("cmp_", stringify!($t)), CMP_LE)
            }
            fn gt(
                a: &<Self as Backend<$t>>::Storage,
                al: &Layout,
                b: &<Self as Backend<$t>>::Storage,
                bl: &Layout,
            ) -> <Self as Backend<bool>>::Storage {
                cmp_kernel(a, al, b, bl, concat!("cmp_", stringify!($t)), CMP_GT)
            }
            fn ge(
                a: &<Self as Backend<$t>>::Storage,
                al: &Layout,
                b: &<Self as Backend<$t>>::Storage,
                bl: &Layout,
            ) -> <Self as Backend<bool>>::Storage {
                cmp_kernel(a, al, b, bl, concat!("cmp_", stringify!($t)), CMP_GE)
            }
        }

        impl FloatPredicateOps<$t> for Cuda {
            fn is_nan(
                a: &<Self as Backend<$t>>::Storage,
                al: &Layout,
            ) -> <Self as Backend<bool>>::Storage {
                pred_kernel(a, al, concat!("pred_", stringify!($t)), PRED_IS_NAN)
            }
            fn is_finite(
                a: &<Self as Backend<$t>>::Storage,
                al: &Layout,
            ) -> <Self as Backend<bool>>::Storage {
                pred_kernel(a, al, concat!("pred_", stringify!($t)), PRED_IS_FINITE)
            }
        }

        impl SelectOps<$t> for Cuda {
            fn select(
                cond: &<Self as Backend<bool>>::Storage,
                cond_l: &Layout,
                a: &<Self as Backend<$t>>::Storage,
                al: &Layout,
                b: &<Self as Backend<$t>>::Storage,
                bl: &Layout,
            ) -> <Self as Backend<$t>>::Storage {
                select_kernel(
                    cond,
                    cond_l,
                    a,
                    al,
                    b,
                    bl,
                    concat!("select_", stringify!($t)),
                )
            }
        }
    };
}

impl_cuda_float!(f32);
impl_cuda_float!(f64);

// --- casts -----------------------------------------------------------------

fn cast_kernel<A, B>(inp: &CudaSlice<A>, layout: &Layout, kname: &'static str) -> CudaSlice<B>
where
    A: DeviceRepr + ValidAsZeroBits + CudaKernel,
    B: DeviceRepr + ValidAsZeroBits,
{
    let stream = inp.stream().clone();
    let n = layout.size();
    let mut out = stream.alloc_zeros::<B>(n).expect("alloc");
    if n == 0 {
        return out;
    }
    let owned = if layout.is_contiguous() {
        None
    } else {
        Some(gather(inp, layout))
    };
    let input = owned.as_ref().unwrap_or(inp);
    let f = get_func(&stream, kname);
    let n64 = n as u64;
    unsafe {
        stream
            .launch_builder(&f)
            .arg(&mut out)
            .arg(input)
            .arg(&n64)
            .launch(LaunchConfig::for_num_elems(n as u32))
    }
    .expect("launch cast");
    drop(owned);
    out
}

macro_rules! impl_cast {
    ($src:ty, $dst:ty, $kernel:literal) => {
        impl CastOps<$src, $dst> for Cuda {
            fn cast(
                a: &<Self as Backend<$src>>::Storage,
                al: &Layout,
            ) -> <Self as Backend<$dst>>::Storage {
                cast_kernel(a, al, $kernel)
            }
        }
    };
}

// identity casts (deep clone)
macro_rules! impl_identity_cast {
    ($t:ty) => {
        impl CastOps<$t, $t> for Cuda {
            fn cast(
                a: &<Self as Backend<$t>>::Storage,
                al: &Layout,
            ) -> <Self as Backend<$t>>::Storage {
                if al.is_contiguous() {
                    a.clone()
                } else {
                    gather(a, al)
                }
            }
        }
    };
}

impl_cast!(f32, f64, "cast_f32_to_f64");
impl_cast!(f64, f32, "cast_f64_to_f32");
impl_cast!(bool, f32, "cast_bool_to_f32");
impl_cast!(bool, f64, "cast_bool_to_f64");
impl_identity_cast!(f32);
impl_identity_cast!(f64);
impl_identity_cast!(bool);
