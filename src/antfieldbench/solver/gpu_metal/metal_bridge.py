"""ctypes + cached Objective-C/Metal compute shader bridge for Apple Silicon.

Compiles a small Objective-C + Metal Shading Language (MSL) shared library once
using macOS ``clang`` and caches it under
``$XDG_CACHE_HOME/antfieldbench/metal/`` (or ``~/.cache/antfieldbench/metal/``).
When macOS/Metal/``clang`` is unavailable or compilation/dispatch fails, every
helper returns ``None`` cleanly so callers fall back to Apple Accelerate CPU.
"""
from __future__ import annotations

import contextlib
import ctypes
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

import numpy as np

_OBJC_METAL_SOURCE = r"""
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdint.h>
#include <string.h>

static const char *kAfbMetalMSL =
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"\n"
"constant float kInv4Pi = 0.07957747154594767f;\n"
"constant float kTwoPi  = 6.283185307179586f;\n"
"\n"
"struct PwsParams {\n"
"    int   n;\n"
"    float inv_lambda;\n"
"    float omega_mu0;\n"
"    float inv_omega_eps0;\n"
"    float scalar_sign;\n"
"};\n"
"\n"
"struct RwgParams {\n"
"    int   n_o;\n"
"    int   n_s;\n"
"    float inv_lambda;\n"
"};\n"
"\n"
"kernel void pws_far_z2(\n"
"    constant PwsParams &prm      [[buffer(0)]],\n"
"    device const float3 *los     [[buffer(1)]],\n"
"    device const float3 *his     [[buffer(2)]],\n"
"    device const float3 *los_s   [[buffer(3)]],\n"
"    device const float3 *his_s   [[buffer(4)]],\n"
"    device const float3 *tans    [[buffer(5)]],\n"
"    device const float3 *ctans_s [[buffer(6)]],\n"
"    device const float  *lengths [[buffer(7)]],\n"
"    device const float  *radii   [[buffer(8)]],\n"
"    device const float  *wm_f    [[buffer(9)]],\n"
"    device const float  *wp_f    [[buffer(10)]],\n"
"    device const float  *dm_f    [[buffer(11)]],\n"
"    device const float  *dp_f    [[buffer(12)]],\n"
"    device float2       *z2_out  [[buffer(13)]],\n"
"    uint2 gid [[thread_position_in_grid]])\n"
"{\n"
"    int i = int(gid.x);\n"
"    int j = int(gid.y);\n"
"    int n = prm.n;\n"
"    if (i >= n || j >= n) return;\n"
"\n"
"    const float xi_far[2] = { 0.21132486540518713f, 0.7886751345948129f };\n"
"    float3 lo_m = los[i];\n"
"    float3 d_m  = his[i] - lo_m;\n"
"    float3 lo_n = los_s[j];\n"
"    float3 d_n  = his_s[j] - lo_n;\n"
"    float a2 = radii[i] * radii[j];\n"
"\n"
"    float2 v00 = float2(0.0f), v01 = float2(0.0f), v10 = float2(0.0f), v11 = float2(0.0f);\n"
"    float2 s00 = float2(0.0f), s01 = float2(0.0f), s10 = float2(0.0f), s11 = float2(0.0f);\n"
"\n"
"    for (int p = 0; p < 2; ++p) {\n"
"        float3 xm = lo_m + xi_far[p] * d_m;\n"
"        float wmp = wm_f[i * 2 + p];\n"
"        float wpp = wp_f[i * 2 + p];\n"
"        float dmp = dm_f[i * 2 + p];\n"
"        float dpp = dp_f[i * 2 + p];\n"
"        for (int q = 0; q < 2; ++q) {\n"
"            float3 xn = lo_n + xi_far[q] * d_n;\n"
"            float wmq = wm_f[j * 2 + q];\n"
"            float wpq = wp_f[j * 2 + q];\n"
"            float dmq = dm_f[j * 2 + q];\n"
"            float dpq = dp_f[j * 2 + q];\n"
"            float3 df = xm - xn;\n"
"            float r2 = dot(df, df) + a2;\n"
"            float r = sqrt(max(r2, 1.0e-24f));\n"
"            float cyc = r * prm.inv_lambda;\n"
"            float ph = -kTwoPi * (cyc - floor(cyc));\n"
"            float inv_r = kInv4Pi / r;\n"
"            float2 g = float2(cos(ph) * inv_r, sin(ph) * inv_r);\n"
"            v00 += (wmp * wmq) * g;\n"
"            v01 += (wmp * wpq) * g;\n"
"            v10 += (wpp * wmq) * g;\n"
"            v11 += (wpp * wpq) * g;\n"
"            s00 += (dmp * dmq) * g;\n"
"            s01 += (dmp * dpq) * g;\n"
"            s10 += (dpp * dmq) * g;\n"
"            s11 += (dpp * dpq) * g;\n"
"        }\n"
"    }\n"
"\n"
"    float td = dot(tans[i], ctans_s[j]);\n"
"    float cv = prm.omega_mu0 * lengths[i] * lengths[j] * td;\n"
"    float cs = -prm.scalar_sign * prm.inv_omega_eps0;\n"
"\n"
"    int n2 = 2 * n;\n"
"    int r0 = 2 * i;\n"
"    int c0 = 2 * j;\n"
"    // (0 + j*cv)*v + (0 + j*cs)*s = (-cv*v.y - cs*s.y, cv*v.x + cs*s.x)\n"
"    z2_out[r0 * n2 + c0]         = float2(-cv * v00.y - cs * s00.y, cv * v00.x + cs * s00.x);\n"
"    z2_out[r0 * n2 + c0 + 1]     = float2(-cv * v01.y - cs * s01.y, cv * v01.x + cs * s01.x);\n"
"    z2_out[(r0 + 1) * n2 + c0]   = float2(-cv * v10.y - cs * s10.y, cv * v10.x + cs * s10.x);\n"
"    z2_out[(r0 + 1) * n2 + c0+1] = float2(-cv * v11.y - cs * s11.y, cv * v11.x + cs * s11.x);\n"
"}\n"
"\n"
"kernel void rwg_far_s0(\n"
"    constant RwgParams &prm      [[buffer(0)]],\n"
"    device const float3 *cents_o [[buffer(1)]],\n"
"    device const float  *areas_o [[buffer(2)]],\n"
"    device const float3 *cents_s [[buffer(3)]],\n"
"    device const float  *areas_s [[buffer(4)]],\n"
"    device float2       *s0_out  [[buffer(5)]],\n"
"    uint2 gid [[thread_position_in_grid]])\n"
"{\n"
"    int i = int(gid.x);\n"
"    int j = int(gid.y);\n"
"    if (i >= prm.n_o || j >= prm.n_s) return;\n"
"    float3 df = cents_o[i] - cents_s[j];\n"
"    float r = length(df);\n"
"    if (r <= 1.0e-12f) {\n"
"        s0_out[i * prm.n_s + j] = float2(0.0f, 0.0f);\n"
"        return;\n"
"    }\n"
"    float cyc = r * prm.inv_lambda;\n"
"    float ph = -kTwoPi * (cyc - floor(cyc));\n"
"    float amp = areas_o[i] * areas_s[j] * kInv4Pi / r;\n"
"    s0_out[i * prm.n_s + j] = float2(cos(ph) * amp, sin(ph) * amp);\n"
"}\n";

typedef struct {
    int   n;
    float inv_lambda;
    float omega_mu0;
    float inv_omega_eps0;
    float scalar_sign;
} AfbPwsParams;

typedef struct {
    int   n_o;
    int   n_s;
    float inv_lambda;
} AfbRwgParams;

static id<MTLDevice> g_device = nil;
static id<MTLCommandQueue> g_queue = nil;
static id<MTLComputePipelineState> g_pws_pipe = nil;
static id<MTLComputePipelineState> g_rwg_pipe = nil;
static int g_init_ok = 0;

static void afb_metal_init(void) {
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        @autoreleasepool {
            g_device = MTLCreateSystemDefaultDevice();
            if (!g_device) return;
            g_queue = [g_device newCommandQueue];
            if (!g_queue) return;
            NSError *err = nil;
            NSString *src = [NSString stringWithUTF8String:kAfbMetalMSL];
            id<MTLLibrary> lib = [g_device newLibraryWithSource:src options:nil error:&err];
            if (!lib) return;
            id<MTLFunction> fn_pws = [lib newFunctionWithName:@"pws_far_z2"];
            id<MTLFunction> fn_rwg = [lib newFunctionWithName:@"rwg_far_s0"];
            if (!fn_pws || !fn_rwg) return;
            g_pws_pipe = [g_device newComputePipelineStateWithFunction:fn_pws error:&err];
            if (!g_pws_pipe) return;
            g_rwg_pipe = [g_device newComputePipelineStateWithFunction:fn_rwg error:&err];
            if (!g_rwg_pipe) return;
            g_init_ok = 1;
        }
    });
}

static id<MTLBuffer> afb_buf_copy(const void *ptr, size_t nbytes) {
    return [g_device newBufferWithBytes:ptr
                                 length:(nbytes > 0 ? nbytes : 16)
                                options:MTLResourceStorageModeShared];
}

int afb_metal_device_info(char *name_buf, int name_cap, uint64_t *mem_bytes_out) {
    @autoreleasepool {
        afb_metal_init();
        if (!g_init_ok || !g_device) return 0;
        if (name_buf && name_cap > 0) {
            const char *cname = [[g_device name] UTF8String];
            if (!cname) cname = "Apple Metal GPU";
            strncpy(name_buf, cname, (size_t)(name_cap - 1));
            name_buf[name_cap - 1] = '\0';
        }
        if (mem_bytes_out) {
            *mem_bytes_out = (uint64_t)[g_device recommendedMaxWorkingSetSize];
        }
        return 1;
    }
}

int afb_metal_pws_far_z2(
    int n,
    float inv_lambda,
    float omega_mu0,
    float inv_omega_eps0,
    float scalar_sign,
    const float *los,
    const float *his,
    const float *los_s,
    const float *his_s,
    const float *tans,
    const float *cur_tans_s,
    const float *lengths,
    const float *radii,
    const float *wm_f,
    const float *wp_f,
    const float *dm_f,
    const float *dp_f,
    float *z2_out)
{
    @autoreleasepool {
        afb_metal_init();
        if (!g_init_ok || n <= 0) return 0;

        size_t vec_bytes = (size_t)n * 4 * sizeof(float);
        size_t s_bytes   = (size_t)n * sizeof(float);
        size_t q_bytes   = (size_t)n * 2 * sizeof(float);
        size_t out_bytes = (size_t)(2 * n) * (size_t)(2 * n) * 2 * sizeof(float);

        AfbPwsParams prm;
        prm.n = n;
        prm.inv_lambda = inv_lambda;
        prm.omega_mu0 = omega_mu0;
        prm.inv_omega_eps0 = inv_omega_eps0;
        prm.scalar_sign = scalar_sign;

        id<MTLBuffer> b_los   = afb_buf_copy(los, vec_bytes);
        id<MTLBuffer> b_his   = afb_buf_copy(his, vec_bytes);
        id<MTLBuffer> b_los_s = afb_buf_copy(los_s, vec_bytes);
        id<MTLBuffer> b_his_s = afb_buf_copy(his_s, vec_bytes);
        id<MTLBuffer> b_tan   = afb_buf_copy(tans, vec_bytes);
        id<MTLBuffer> b_ctan  = afb_buf_copy(cur_tans_s, vec_bytes);
        id<MTLBuffer> b_len   = afb_buf_copy(lengths, s_bytes);
        id<MTLBuffer> b_rad   = afb_buf_copy(radii, s_bytes);
        id<MTLBuffer> b_wm    = afb_buf_copy(wm_f, q_bytes);
        id<MTLBuffer> b_wp    = afb_buf_copy(wp_f, q_bytes);
        id<MTLBuffer> b_dm    = afb_buf_copy(dm_f, q_bytes);
        id<MTLBuffer> b_dp    = afb_buf_copy(dp_f, q_bytes);
        id<MTLBuffer> b_out   = [g_device newBufferWithLength:out_bytes
                                                      options:MTLResourceStorageModeShared];
        if (!b_los || !b_his || !b_los_s || !b_his_s || !b_tan || !b_ctan ||
            !b_len || !b_rad || !b_wm || !b_wp || !b_dm || !b_dp || !b_out) {
            return 0;
        }

        id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
        if (!cmd) return 0;
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!enc) return 0;
        [enc setComputePipelineState:g_pws_pipe];
        [enc setBytes:&prm length:sizeof(prm) atIndex:0];
        [enc setBuffer:b_los   offset:0 atIndex:1];
        [enc setBuffer:b_his   offset:0 atIndex:2];
        [enc setBuffer:b_los_s offset:0 atIndex:3];
        [enc setBuffer:b_his_s offset:0 atIndex:4];
        [enc setBuffer:b_tan   offset:0 atIndex:5];
        [enc setBuffer:b_ctan  offset:0 atIndex:6];
        [enc setBuffer:b_len   offset:0 atIndex:7];
        [enc setBuffer:b_rad   offset:0 atIndex:8];
        [enc setBuffer:b_wm    offset:0 atIndex:9];
        [enc setBuffer:b_wp    offset:0 atIndex:10];
        [enc setBuffer:b_dm    offset:0 atIndex:11];
        [enc setBuffer:b_dp    offset:0 atIndex:12];
        [enc setBuffer:b_out   offset:0 atIndex:13];

        MTLSize grid = MTLSizeMake((NSUInteger)n, (NSUInteger)n, 1);
        NSUInteger tg_x = 16;
        NSUInteger tg_y = 16;
        if (n < 16) { tg_x = (NSUInteger)n; tg_y = (NSUInteger)n; }
        MTLSize tg = MTLSizeMake(tg_x, tg_y, 1);
        [enc dispatchThreads:grid threadsPerThreadgroup:tg];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if ([cmd status] != MTLCommandBufferStatusCompleted) return 0;

        memcpy(z2_out, [b_out contents], out_bytes);
        return 1;
    }
}

int afb_metal_rwg_far_s0(
    int n_o,
    int n_s,
    float inv_lambda,
    const float *cents_o,
    const float *areas_o,
    const float *cents_s,
    const float *areas_s,
    float *s0_out)
{
    @autoreleasepool {
        afb_metal_init();
        if (!g_init_ok || n_o <= 0 || n_s <= 0) return 0;

        size_t co_bytes = (size_t)n_o * 4 * sizeof(float);
        size_t ao_bytes = (size_t)n_o * sizeof(float);
        size_t cs_bytes = (size_t)n_s * 4 * sizeof(float);
        size_t as_bytes = (size_t)n_s * sizeof(float);
        size_t out_bytes = (size_t)n_o * (size_t)n_s * 2 * sizeof(float);

        AfbRwgParams prm;
        prm.n_o = n_o;
        prm.n_s = n_s;
        prm.inv_lambda = inv_lambda;

        id<MTLBuffer> b_co  = afb_buf_copy(cents_o, co_bytes);
        id<MTLBuffer> b_ao  = afb_buf_copy(areas_o, ao_bytes);
        id<MTLBuffer> b_cs  = afb_buf_copy(cents_s, cs_bytes);
        id<MTLBuffer> b_as  = afb_buf_copy(areas_s, as_bytes);
        id<MTLBuffer> b_out = [g_device newBufferWithLength:out_bytes
                                                     options:MTLResourceStorageModeShared];
        if (!b_co || !b_ao || !b_cs || !b_as || !b_out) return 0;

        id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
        if (!cmd) return 0;
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!enc) return 0;
        [enc setComputePipelineState:g_rwg_pipe];
        [enc setBytes:&prm length:sizeof(prm) atIndex:0];
        [enc setBuffer:b_co  offset:0 atIndex:1];
        [enc setBuffer:b_ao  offset:0 atIndex:2];
        [enc setBuffer:b_cs  offset:0 atIndex:3];
        [enc setBuffer:b_as  offset:0 atIndex:4];
        [enc setBuffer:b_out offset:0 atIndex:5];

        MTLSize grid = MTLSizeMake((NSUInteger)n_o, (NSUInteger)n_s, 1);
        NSUInteger tg_x = (n_o < 16) ? (NSUInteger)n_o : 16;
        NSUInteger tg_y = (n_s < 16) ? (NSUInteger)n_s : 16;
        MTLSize tg = MTLSizeMake(tg_x, tg_y, 1);
        [enc dispatchThreads:grid threadsPerThreadgroup:tg];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if ([cmd status] != MTLCommandBufferStatusCompleted) return 0;

        memcpy(s0_out, [b_out contents], out_bytes);
        return 1;
    }
}
"""

_LIB_LOCK = threading.Lock()
_CACHED_LIB: ctypes.CDLL | None = None
_LOAD_ATTEMPTED = False
_LAST_ERROR = ""


def _cache_dylib_path() -> Path:
    src_hash = hashlib.sha256(_OBJC_METAL_SOURCE.encode("utf-8")).hexdigest()[:12]
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg) if xdg else (Path.home() / ".cache")
    return base / "antfieldbench" / "metal" / f"libafb_metal_{src_hash}.dylib"


def _bind_abi(lib: ctypes.CDLL) -> ctypes.CDLL:
    c_flt_p = ctypes.POINTER(ctypes.c_float)
    lib.afb_metal_device_info.argtypes = [
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.afb_metal_device_info.restype = ctypes.c_int

    lib.afb_metal_pws_far_z2.argtypes = [
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        c_flt_p,
        c_flt_p,
        c_flt_p,
        c_flt_p,
        c_flt_p,
        c_flt_p,
        c_flt_p,
        c_flt_p,
        c_flt_p,
        c_flt_p,
        c_flt_p,
        c_flt_p,
        c_flt_p,
    ]
    lib.afb_metal_pws_far_z2.restype = ctypes.c_int

    lib.afb_metal_rwg_far_s0.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        c_flt_p,
        c_flt_p,
        c_flt_p,
        c_flt_p,
        c_flt_p,
    ]
    lib.afb_metal_rwg_far_s0.restype = ctypes.c_int
    return lib


def last_metal_error() -> str:
    return _LAST_ERROR


def _reset_metal_cache() -> None:
    global _CACHED_LIB, _LOAD_ATTEMPTED, _LAST_ERROR
    with _LIB_LOCK:
        _CACHED_LIB = None
        _LOAD_ATTEMPTED = False
        _LAST_ERROR = ""


def load_metal_library() -> ctypes.CDLL | None:
    """Compile (once) and load the cached Objective-C/Metal ``.dylib``."""
    global _CACHED_LIB, _LOAD_ATTEMPTED, _LAST_ERROR
    if sys.platform != "darwin":
        _LAST_ERROR = "Metal is only available on macOS"
        return None
    with _LIB_LOCK:
        if _LOAD_ATTEMPTED:
            return _CACHED_LIB
        _LOAD_ATTEMPTED = True
        dylib_path = _cache_dylib_path()
        if not dylib_path.exists():
            clang = shutil.which("clang")
            if not clang:
                _LAST_ERROR = "macOS clang compiler not found on PATH"
                return None
            dylib_path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(
                prefix=".afb_metal_", suffix=".dylib", dir=str(dylib_path.parent)
            )
            os.close(fd)
            try:
                proc = subprocess.run(
                    [
                        clang,
                        "-O3",
                        "-shared",
                        "-fPIC",
                        "-fobjc-arc",
                        "-framework",
                        "Metal",
                        "-framework",
                        "Foundation",
                        "-o",
                        tmp_name,
                        "-x",
                        "objective-c",
                        "-",
                    ],
                    input=_OBJC_METAL_SOURCE.encode("utf-8"),
                    capture_output=True,
                    timeout=30,
                    check=False,
                )
                if proc.returncode != 0:
                    err_txt = proc.stderr.decode("utf-8", errors="replace").strip()
                    _LAST_ERROR = err_txt.splitlines()[0] if err_txt else "clang failed"
                    with contextlib.suppress(OSError):
                        os.unlink(tmp_name)
                    return None
                os.replace(tmp_name, dylib_path)
            except Exception as exc:  # pragma: no cover - defensive
                _LAST_ERROR = f"{type(exc).__name__}: {exc}"
                with contextlib.suppress(OSError):
                    os.unlink(tmp_name)
                return None
        try:
            lib = _bind_abi(ctypes.CDLL(str(dylib_path)))
            _CACHED_LIB = lib
            _LAST_ERROR = ""
            return lib
        except Exception as exc:  # pragma: no cover - defensive
            _LAST_ERROR = f"failed to load Metal dylib: {exc}"
            return None


def metal_device_info() -> tuple[str, int] | None:
    """Return ``(device_name, max_working_set_bytes)`` or ``None``."""
    lib = load_metal_library()
    if lib is None:
        return None
    buf = ctypes.create_string_buffer(256)
    mem = ctypes.c_uint64(0)
    ok = lib.afb_metal_device_info(buf, len(buf), ctypes.byref(mem))
    if not ok:
        return None
    name = buf.value.decode("utf-8", errors="replace").strip() or "Apple Metal GPU"
    return name, int(mem.value)


def _pack_vec3_to_float4(arr: np.ndarray) -> np.ndarray:
    """Pack ``(N, 3)`` array into 16-byte-aligned Metal ``float3`` (stride 4 floats)."""
    n = int(arr.shape[0])
    out = np.zeros((n, 4), dtype=np.float32)
    out[:, :3] = np.asarray(arr, dtype=np.float32)
    return np.ascontiguousarray(out)


def _f32_ptr(arr: np.ndarray):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def metal_pws_far_z2(
    los: np.ndarray,
    his: np.ndarray,
    los_s: np.ndarray,
    his_s: np.ndarray,
    tans: np.ndarray,
    cur_tans_s: np.ndarray,
    lengths: np.ndarray,
    radii: np.ndarray,
    k: float,
    omega: float,
    scalar_sign: float,
    pm_f: np.ndarray,
    pp_f: np.ndarray,
    dpm_f: np.ndarray,
    dpp_f: np.ndarray,
) -> np.ndarray | None:
    """Compute full ``(2N, 2N)`` PWS far-field matrix on Metal GPU (complex128).

    Returns ``None`` on failure so the caller can fall back cleanly to CPU.
    """
    lib = load_metal_library()
    if lib is None:
        return None
    n = int(lengths.shape[0])
    if n <= 0:
        return np.zeros((0, 0), dtype=np.complex128)

    from ...constants import EPS0, MU0

    inv_lambda = float(k / (2.0 * np.pi))
    omega_mu0 = float(omega * MU0)
    inv_omega_eps0 = float(1.0 / (omega * EPS0))

    # Pre-multiply 2-point Gauss-Legendre weight 0.5 directly into basis arrays.
    wm_f = np.ascontiguousarray(0.5 * pm_f, dtype=np.float32)
    wp_f = np.ascontiguousarray(0.5 * pp_f, dtype=np.float32)
    dm_f = np.ascontiguousarray(0.5 * dpm_f, dtype=np.float32)
    dp_f = np.ascontiguousarray(0.5 * dpp_f, dtype=np.float32)

    b_los = _pack_vec3_to_float4(los)
    b_his = _pack_vec3_to_float4(his)
    b_los_s = _pack_vec3_to_float4(los_s)
    b_his_s = _pack_vec3_to_float4(his_s)
    b_tan = _pack_vec3_to_float4(tans)
    b_ctan = _pack_vec3_to_float4(cur_tans_s)
    b_len = np.ascontiguousarray(lengths, dtype=np.float32)
    b_rad = np.ascontiguousarray(radii, dtype=np.float32)
    out_c64 = np.empty((2 * n, 2 * n), dtype=np.complex64)

    ok = lib.afb_metal_pws_far_z2(
        n,
        inv_lambda,
        omega_mu0,
        inv_omega_eps0,
        float(scalar_sign),
        _f32_ptr(b_los),
        _f32_ptr(b_his),
        _f32_ptr(b_los_s),
        _f32_ptr(b_his_s),
        _f32_ptr(b_tan),
        _f32_ptr(b_ctan),
        _f32_ptr(b_len),
        _f32_ptr(b_rad),
        _f32_ptr(wm_f),
        _f32_ptr(wp_f),
        _f32_ptr(dm_f),
        _f32_ptr(dp_f),
        _f32_ptr(out_c64.view(np.float32)),
    )
    if not ok:
        return None
    return np.ascontiguousarray(out_c64, dtype=np.complex128)


def metal_rwg_far_s0(
    cents_o: np.ndarray,
    areas_o: np.ndarray,
    cents_s: np.ndarray,
    areas_s: np.ndarray,
    k: float,
) -> np.ndarray | None:
    """Compute ``(T_o, T_s)`` RWG centroid scalar moment ``S0`` on Metal GPU."""
    lib = load_metal_library()
    if lib is None:
        return None
    n_o = int(areas_o.shape[0])
    n_s = int(areas_s.shape[0])
    if n_o <= 0 or n_s <= 0:
        return np.zeros((n_o, n_s), dtype=np.complex128)

    inv_lambda = float(k / (2.0 * np.pi))
    b_co = _pack_vec3_to_float4(cents_o)
    b_ao = np.ascontiguousarray(areas_o, dtype=np.float32)
    b_cs = _pack_vec3_to_float4(cents_s)
    b_as = np.ascontiguousarray(areas_s, dtype=np.float32)
    out_c64 = np.empty((n_o, n_s), dtype=np.complex64)

    ok = lib.afb_metal_rwg_far_s0(
        n_o,
        n_s,
        inv_lambda,
        _f32_ptr(b_co),
        _f32_ptr(b_ao),
        _f32_ptr(b_cs),
        _f32_ptr(b_as),
        _f32_ptr(out_c64.view(np.float32)),
    )
    if not ok:
        return None
    return np.ascontiguousarray(out_c64, dtype=np.complex128)
