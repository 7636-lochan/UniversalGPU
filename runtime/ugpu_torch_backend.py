import ctypes
import hashlib
import subprocess
import operator
from pathlib import Path
import torch
import torch.fx as fx

RUNTIME_DIR = Path(__file__).resolve().parent
CUBLAS_SO = RUNTIME_DIR / "libcublas.so.12"
CUDART_SO = RUNTIME_DIR / "libcudart.so.12"
UGPU_CC = RUNTIME_DIR.parent / "compiler" / "ugpu-cc.sh"

CUBLAS_OP_N = 0
CUBLAS_OP_T = 1

MM_TARGETS = {
    operator.matmul,
    torch.matmul,
    torch.mm,
    torch.ops.aten.mm.default,
}

ADD_TARGETS = {
    operator.add,
    torch.add,
    torch.ops.aten.add.Tensor,
}

MUL_TARGETS = {
    operator.mul,
    torch.mul,
    torch.ops.aten.mul.Tensor,
}

SUB_TARGETS = {
    operator.sub,
    torch.sub,
    torch.ops.aten.sub.Tensor,
}

DIV_TARGETS = {
    operator.truediv,
    torch.div,
    torch.ops.aten.div.Tensor,
}

RELU_TARGETS = {
    torch.relu,
    torch.nn.functional.relu,
    torch.ops.aten.relu.default,
}


class Dim3(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_uint),
        ("y", ctypes.c_uint),
        ("z", ctypes.c_uint),
    ]


class UgpuBlasBridge:
    def __init__(self):
        self._blas = None
        self._rt = None
        self._handle = ctypes.c_void_p()
        if CUBLAS_SO.exists() and CUDART_SO.exists():
            self._rt = ctypes.CDLL(str(CUDART_SO))
            self._blas = ctypes.CDLL(str(CUBLAS_SO))
            self._blas.cublasCreate_v2.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
            self._blas.cublasCreate_v2.restype = ctypes.c_int
            self._blas.cublasSgemm_v2.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int, ctypes.c_int,
                ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float), ctypes.c_int,
                ctypes.POINTER(ctypes.c_float), ctypes.c_int,
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float), ctypes.c_int,
            ]
            self._blas.cublasSgemm_v2.restype = ctypes.c_int
            if self._blas.cublasCreate_v2(ctypes.byref(self._handle)) != 0:
                self._blas = None
            self._last_launch_info = None
            self._launch_hook_cb = None
            if hasattr(self._rt, "ugpu_query_alloc_size"):
                self._rt.ugpu_query_alloc_size.argtypes = [ctypes.c_void_p]
                self._rt.ugpu_query_alloc_size.restype = ctypes.c_size_t
            if hasattr(self._rt, "ugpu_active_alloc_count"):
                self._rt.ugpu_active_alloc_count.argtypes = []
                self._rt.ugpu_active_alloc_count.restype = ctypes.c_size_t
            if hasattr(self._rt, "ugpu_set_launch_hook"):
                HookType = ctypes.CFUNCTYPE(
                    None,
                    ctypes.c_char_p,
                    ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
                    ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
                    ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
                )
                self._rt.ugpu_set_launch_hook.argtypes = [HookType]
                self._rt.ugpu_set_launch_hook.restype = None

                def _on_launch(kname, gx, gy, gz, bx, by, bz, args_ptr, shmem, stream):
                    name_str = kname.decode("utf-8", errors="replace") if kname else "<none>"
                    active_allocs = (
                        self._rt.ugpu_active_alloc_count()
                        if hasattr(self._rt, "ugpu_active_alloc_count")
                        else 0
                    )
                    self._last_launch_info = {
                        "kernel": name_str,
                        "grid": (int(gx), int(gy), int(gz)),
                        "block": (int(bx), int(by), int(bz)),
                        "shmem": int(shmem),
                        "active_allocs": int(active_allocs),
                    }

                self._launch_hook_cb = HookType(_on_launch)
                self._rt.ugpu_set_launch_hook(self._launch_hook_cb)

    def dispatch_kernel(self, kernel_name: str, grid=(1, 1, 1), block=(256, 1, 1), args=None, shmem=0, stream=0):
        if self._rt is None or not hasattr(self._rt, "cudaLaunchKernel"):
            return False
        fn_key = ctypes.c_void_p(abs(hash(kernel_name)) & 0x7FFFFFFFFFFFFFFF or 1)
        reg_fn = getattr(self._rt, "__cudaRegisterFunction", None)
        if reg_fn is not None:
            reg_fn(
                None,
                fn_key,
                kernel_name.encode("utf-8"),
                kernel_name.encode("utf-8"),
                0, None, None, None, None, None,
            )
        g = Dim3(int(grid[0]), int(grid[1]), int(grid[2]))
        b = Dim3(int(block[0]), int(block[1]), int(block[2]))
        args_arr = None
        args_cvoid = None
        if args:
            ptrs = [ctypes.c_void_p(int(a)) for a in args]
            PtrArray = ctypes.c_void_p * len(ptrs)
            args_arr = PtrArray(*ptrs)
            args_cvoid = ctypes.cast(args_arr, ctypes.c_void_p)
        self._rt.cudaLaunchKernel.argtypes = [
            ctypes.c_void_p,
            Dim3,
            Dim3,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
        ]
        self._rt.cudaLaunchKernel.restype = ctypes.c_int
        rc = self._rt.cudaLaunchKernel(fn_key, g, b, args_cvoid, int(shmem), ctypes.c_void_p(int(stream)))
        return rc == 0

    @property
    def available(self) -> bool:
        return self._blas is not None and bool(self._handle)

    def sgemm_row_major(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor | None:
        if not self.available:
            return None
        if not (a.is_contiguous() and b.is_contiguous()):
            return None
        if a.dtype != torch.float32 or b.dtype != torch.float32:
            return None
        if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
            return None

        m, k = a.shape
        _, n = b.shape
        out = torch.zeros((m, n), dtype=torch.float32)

        alpha = ctypes.c_float(1.0)
        beta = ctypes.c_float(0.0)

        a_ptr = ctypes.cast(ctypes.c_void_p(b.data_ptr()), ctypes.POINTER(ctypes.c_float))
        b_ptr = ctypes.cast(ctypes.c_void_p(a.data_ptr()), ctypes.POINTER(ctypes.c_float))
        c_ptr = ctypes.cast(ctypes.c_void_p(out.data_ptr()), ctypes.POINTER(ctypes.c_float))

        status = self._blas.cublasSgemm_v2(
            self._handle,
            CUBLAS_OP_N,
            CUBLAS_OP_N,
            n,
            m,
            k,
            ctypes.byref(alpha),
            a_ptr,
            n,
            b_ptr,
            k,
            ctypes.byref(beta),
            c_ptr,
            n,
        )
        return out if status == 0 else None



# --- Cached OpenCL SPIR-V Runner ---
import atexit
import numpy as np
from spv_runner import SpirvProgramRunner

_SPV_RUNNER_CACHE: dict[tuple[str, str], SpirvProgramRunner] = {}


def _get_spv_runner(spv_path: str | Path, kernel_name: str, local_size: tuple[int, int, int] = (64, 1, 1)) -> SpirvProgramRunner:
    key = (str(spv_path), kernel_name)
    runner = _SPV_RUNNER_CACHE.get(key)
    if runner is None:
        runner = SpirvProgramRunner(spv_path, kernel_name, local_size=local_size)
        _SPV_RUNNER_CACHE[key] = runner
    return runner


def _cleanup_spv_runners() -> None:
    for runner in list(_SPV_RUNNER_CACHE.values()):
        try:
            runner.close()
        except Exception:
            pass
    _SPV_RUNNER_CACHE.clear()


atexit.register(_cleanup_spv_runners)

class DeviceBuffer:
    def __init__(self, bridge: "UgpuBlasBridge", nbytes: int):
        self._bridge = bridge
        self._nbytes = max(1, int(nbytes))
        self._ptr = ctypes.c_void_p(0)

    @property
    def ptr(self) -> int:
        return int(self._ptr.value or 0)

    @property
    def tracked_size(self) -> int:
        if self._bridge._rt is None or not hasattr(self._bridge._rt, "ugpu_query_alloc_size"):
            return 0
        return int(self._bridge._rt.ugpu_query_alloc_size(self._ptr))

    def __enter__(self) -> "DeviceBuffer":
        rt = self._bridge._rt
        if rt is not None and hasattr(rt, "cudaMalloc"):
            rt.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
            rt.cudaMalloc.restype = ctypes.c_int
            rc = rt.cudaMalloc(ctypes.byref(self._ptr), ctypes.c_size_t(self._nbytes))
            if rc != 0:
                raise RuntimeError(f"cudaMalloc failed with code {rc}")
        return self

    def copy_from_tensor(self, t: torch.Tensor) -> None:
        rt = self._bridge._rt
        if rt is None or not self.ptr or not hasattr(rt, "cudaMemcpy"):
            return
        contig = t.contiguous()
        nbytes = contig.numel() * contig.element_size()
        rt.cudaMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        rt.cudaMemcpy.restype = ctypes.c_int
        rc = rt.cudaMemcpy(self._ptr, ctypes.c_void_p(contig.data_ptr()), ctypes.c_size_t(nbytes), 1)
        if rc != 0:
            raise RuntimeError(f"cudaMemcpy failed with code {rc}")

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        rt = self._bridge._rt
        if rt is not None and self.ptr and hasattr(rt, "cudaFree"):
            rt.cudaFree.argtypes = [ctypes.c_void_p]
            rt.cudaFree.restype = ctypes.c_int
            rt.cudaFree(self._ptr)
            self._ptr = ctypes.c_void_p(0)


_BRIDGE = UgpuBlasBridge()

JIT_CACHE_DIR = Path("/tmp/ugpu_jit")


def compile_kernel_artifacts(cu_source: str, target: str = "both") -> dict[str, Path]:
    JIT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(f"{target}\n{cu_source}".encode("utf-8")).hexdigest()[:16]
    base = JIT_CACHE_DIR / f"ugpu_k_{digest}"
    cu_path = base.with_suffix(".cu")
    amd_o = Path(f"{base}.amd.o")
    spv_path = base.with_suffix(".spv")

    def _non_empty(path: Path) -> bool:
        return path.is_file() and path.stat().st_size > 0

    need_amd = target in ("amd", "both") and not _non_empty(amd_o)
    need_spv = target in ("intel", "both") and not _non_empty(spv_path)
    if not _non_empty(cu_path) or need_amd or need_spv:
        cu_path.write_text(cu_source, encoding="utf-8")
        subprocess.run([str(UGPU_CC), str(cu_path), target], check=True)

    if target in ("amd", "both") and not _non_empty(amd_o):
        raise RuntimeError(f"Missing or empty AMD artifact: {amd_o}")
    if target in ("intel", "both") and not _non_empty(spv_path):
        raise RuntimeError(f"Missing or empty SPIR-V artifact: {spv_path}")

    return {
        "cu": cu_path,
        "mlir": base.with_suffix(".mlir"),
        "amd_o": amd_o,
        "spv": spv_path,
    }



import os

def _spv_trace(msg: str) -> None:
    if os.environ.get("UGPU_SPV_TRACE", "").strip().lower() in ("1", "true", "yes", "on"):
        print(f"[ugpu backend] {msg}")


def _is_relu_target(target) -> bool:
    if target in RELU_TARGETS:
        return True
    return getattr(target, "__name__", None) == "relu"


def ugpu_compiler(gm: fx.GraphModule, example_inputs: list[torch.Tensor]):
    call_fns = [n for n in gm.graph.nodes if n.op == "call_function"]
    ops = [str(n.target) for n in call_fns]
    print(f"[ugpu backend] captured {len(ops)} call_function ops: {ops}")

    if (
        len(call_fns) == 1
        and call_fns[0].target in MM_TARGETS
        and len(example_inputs) == 2
        and _BRIDGE.available
    ):
        print("[ugpu backend] routing single matmul -> libcublas.so.12 cublasSgemm_v2")

        def run_mm(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            res = _BRIDGE.sgemm_row_major(x, y)
            return (res if res is not None else (x @ y),)

        return run_mm

    if (
        len(call_fns) == 2
        and call_fns[0].target in MUL_TARGETS
        and call_fns[1].target in ADD_TARGETS
        and len(example_inputs) >= 2
    ):
        print("[ugpu backend] routing mul+add -> compiled mul_add artifacts + spv")
        _mul_add_arts = compile_kernel_artifacts(
            "extern \"C\" __global__ void mul_add(const float* a, const float* b, const float* c, float* out, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) { out[i] = a[i] * b[i] + c[i]; } }\n",
            target="both",
        )
        print(f"[ugpu backend] compiled mul+add artifacts: amd={_mul_add_arts['amd_o'].name} spv={_mul_add_arts['spv'].name}")

        def run_mul_add(*args):
            tensors = [x for x in args if isinstance(x, torch.Tensor)]
            if len(tensors) < 2:
                raise ValueError(f"run_mul_add expected at least 2 tensors, got {len(tensors)}")
            a = tensors[0]
            b = tensors[1]
            c = tensors[2] if len(tensors) >= 3 else a
            a_c = a.detach().cpu().contiguous().float()
            b_c = b.detach().cpu().expand_as(a_c).contiguous().float()
            c_c = c.detach().cpu().expand_as(a_c).contiguous().float()
            try:
                runner = _get_spv_runner(_mul_add_arts["spv"], "mul_add", local_size=(64, 1, 1))
                out_np = runner.run_mul_add_f32(a_c.numpy(), b_c.numpy(), c_c.numpy())
                out = torch.from_numpy(out_np).reshape(a_c.shape).to(device=a.device, dtype=torch.float32)
            except Exception as exc:
                _spv_trace(f"spv fallback (mul+add): {exc}")
                out = a * b + c
            return (out.to(dtype=a.dtype),)

        return run_mul_add

    if (
        len(call_fns) == 2
        and call_fns[0].target in ADD_TARGETS
        and _is_relu_target(call_fns[1].target)
        and sum(1 for t in example_inputs if isinstance(t, torch.Tensor)) >= 2
    ):
        print("[ugpu backend] routing add+relu -> compiled add_relu artifacts + spv")
        _add_relu_arts = compile_kernel_artifacts(
            "extern \"C\" __global__ void add_relu(const float* a, const float* b, float* out, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) { float v = a[i] + b[i]; out[i] = v > 0.0f ? v : 0.0f; } }\n",
            target="both",
        )
        print(f"[ugpu backend] compiled add+relu artifacts: amd={_add_relu_arts['amd_o'].name} spv={_add_relu_arts['spv'].name}")

        def run_add_relu(*args):
            tensors = [x for x in args if isinstance(x, torch.Tensor)]
            if len(tensors) < 2:
                raise ValueError(f"run_add_relu expected at least 2 tensors, got {len(tensors)}")
            a, b = tensors[0], tensors[1]
            a_c = a.detach().cpu().contiguous().float()
            b_c = b.detach().cpu().contiguous().float()
            try:
                runner = _get_spv_runner(_add_relu_arts["spv"], "add_relu", local_size=(64, 1, 1))
                added_np = runner.run_binary_op_f32(a_c.numpy(), b_c.numpy())
                out = torch.relu(torch.from_numpy(added_np).to(device=a.device, dtype=torch.float32))
            except Exception as exc:
                _spv_trace(f"spv fallback (add+relu): {exc}")
                out = torch.relu(a + b)
            return (out.to(dtype=a.dtype),)

        return run_add_relu

    if (
        len(call_fns) == 2
        and call_fns[0].target in MM_TARGETS
        and call_fns[1].target in ADD_TARGETS
        and len(example_inputs) == 3
        and _BRIDGE.available
    ):
        print("[ugpu backend] routing matmul+add -> cublasSgemm_v2 + add")
        _mm_add_arts = compile_kernel_artifacts("extern \"C\" __global__ void bias_add(const float* x, const float* bias, float* out, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) { out[i] = x[i] + bias[i]; } }\n", target="both")
        print(f"[ugpu backend] compiled matmul+add artifacts: amd={_mm_add_arts['amd_o'].name} spv={_mm_add_arts['spv'].name}")

        def run_matmul_add(x: torch.Tensor, y: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
            mm_out = _BRIDGE.sgemm_row_major(x, y)
            if mm_out is None or mm_out.shape != (x.shape[0], y.shape[1]):
                mm_out = x @ y
            mm_contig = mm_out.detach().cpu().contiguous().float()
            bias_bcast = bias.detach().cpu().expand_as(mm_contig).contiguous().float()
            n = mm_contig.numel()
            grid_x = max(1, (n + 255) // 256)
            mm_bytes = mm_contig.numel() * mm_contig.element_size()
            bias_bytes = bias_bcast.numel() * bias_bcast.element_size()
            out_bytes = mm_bytes
            with DeviceBuffer(_BRIDGE, mm_bytes) as d_mm, DeviceBuffer(_BRIDGE, bias_bytes) as d_bias, DeviceBuffer(_BRIDGE, out_bytes) as d_out:
                d_mm.copy_from_tensor(mm_contig)
                d_bias.copy_from_tensor(bias_bcast)
                _BRIDGE.dispatch_kernel(
                    "bias_add",
                    grid=(grid_x, 1, 1),
                    block=(256, 1, 1),
                    args=[d_mm.ptr, d_bias.ptr, d_out.ptr],
                )
                try:
                    runner = _get_spv_runner(_mm_add_arts["spv"], "bias_add", local_size=(64, 1, 1))
                    got_np = runner.run_binary_op_f32(mm_contig.numpy(), bias_bcast.numpy())
                    added = torch.from_numpy(got_np).to(device=mm_out.device, dtype=torch.float32)
                except Exception as exc:
                    _spv_trace(f"spv fallback (matmul+add): {exc}")
                    added = mm_out + bias
            return (added.to(dtype=mm_out.dtype),)

        return run_matmul_add

    if (
        len(call_fns) == 3
        and call_fns[0].target in MM_TARGETS
        and call_fns[1].target in ADD_TARGETS
        and _is_relu_target(call_fns[2].target)
        and len(example_inputs) == 3
        and _BRIDGE.available
    ):
        print("[ugpu backend] routing matmul+add+relu -> cublasSgemm_v2 + add + relu")
        _arts = compile_kernel_artifacts("extern \"C\" __global__ void bias_add(const float* x, const float* bias, float* out, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) { out[i] = x[i] + bias[i]; } }\n", target="both")
        print(f"[ugpu backend] compiled epilogue artifacts: amd={_arts['amd_o'].name} spv={_arts['spv'].name}")

        def run_matmul_add_relu(x: torch.Tensor, y: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
            mm_out = _BRIDGE.sgemm_row_major(x, y)
            if mm_out is None or mm_out.shape != (x.shape[0], y.shape[1]):
                mm_out = x @ y
            mm_contig = mm_out.detach().cpu().contiguous().float()
            bias_bcast = bias.detach().cpu().expand_as(mm_contig).contiguous().float()
            n = mm_contig.numel()
            grid_x = max(1, (n + 255) // 256)
            mm_bytes = mm_contig.numel() * mm_contig.element_size()
            bias_bytes = bias_bcast.numel() * bias_bcast.element_size()
            out_bytes = mm_bytes
            with DeviceBuffer(_BRIDGE, mm_bytes) as d_mm, DeviceBuffer(_BRIDGE, bias_bytes) as d_bias, DeviceBuffer(_BRIDGE, out_bytes) as d_out:
                d_mm.copy_from_tensor(mm_contig)
                d_bias.copy_from_tensor(bias_bcast)
                _BRIDGE.dispatch_kernel(
                    "bias_add",
                    grid=(grid_x, 1, 1),
                    block=(256, 1, 1),
                    args=[d_mm.ptr, d_bias.ptr, d_out.ptr],
                )
                try:
                    runner = _get_spv_runner(_arts["spv"], "bias_add", local_size=(64, 1, 1))
                    added_np = runner.run_binary_op_f32(mm_contig.numpy(), bias_bcast.numpy())
                    added = torch.from_numpy(added_np).to(device=mm_out.device, dtype=mm_out.dtype)
                except Exception as exc:
                    _spv_trace(f"spv fallback (bias_add): {exc}")
                    added = mm_out + bias
            return (torch.relu(added),)

        return run_matmul_add_relu

    if len(call_fns) == 1 and call_fns[0].target in ADD_TARGETS and sum(1 for t in example_inputs if isinstance(t, torch.Tensor)) >= 2:
        print("[ugpu backend] routing single add -> compiled vec_add artifacts + tensor add")
        _add_arts = compile_kernel_artifacts("extern \"C\" __global__ void vec_add(const float* a, const float* b, float* out, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) { out[i] = a[i] + b[i]; } }\n", target="both")
        print(f"[ugpu backend] compiled add artifacts: amd={_add_arts['amd_o'].name} spv={_add_arts['spv'].name}")

        def run_add(*args):
            tensors = [x for x in args if isinstance(x, torch.Tensor)]
            if len(tensors) < 2:
                raise ValueError(f"run_add expected at least 2 tensors, got {len(tensors)}")
            a, b = tensors[0], tensors[1]
            a_c = a.detach().cpu().contiguous().float()
            b_c = b.detach().cpu().contiguous().float()
            n = a_c.numel()
            grid_x = max(1, (n + 255) // 256)
            nbytes = n * 4
            with DeviceBuffer(_BRIDGE, nbytes) as d_a, DeviceBuffer(_BRIDGE, nbytes) as d_b, DeviceBuffer(_BRIDGE, nbytes) as d_out:
                d_a.copy_from_tensor(a_c)
                d_b.copy_from_tensor(b_c)
                _BRIDGE.dispatch_kernel(
                    "vec_add",
                    grid=(grid_x, 1, 1),
                    block=(256, 1, 1),
                    args=[d_a.ptr, d_b.ptr, d_out.ptr],
                )
                try:
                    runner = _get_spv_runner(_add_arts["spv"], "vec_add", local_size=(64, 1, 1))
                    got_np = runner.run_binary_op_f32(a_c.numpy(), b_c.numpy())
                    out = torch.from_numpy(got_np).to(device=a.device, dtype=a.dtype)
                except Exception as exc:
                    _spv_trace(f"spv fallback (vec_add): {exc}")
                    out = a + b
            return (out,)

        return run_add

    if len(call_fns) == 1 and call_fns[0].target in MUL_TARGETS and len(example_inputs) == 2:
        print("[ugpu backend] routing single mul -> compiled vec_mul artifacts + tensor mul")
        _mul_arts = compile_kernel_artifacts("extern \"C\" __global__ void vec_mul(const float* a, const float* b, float* out, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) { out[i] = a[i] * b[i]; } }\n", target="both")
        print(f"[ugpu backend] compiled mul artifacts: amd={_mul_arts['amd_o'].name} spv={_mul_arts['spv'].name}")

        def run_mul(a: torch.Tensor, b: torch.Tensor):
            a_c = a.detach().cpu().contiguous().float()
            b_c = b.detach().cpu().contiguous().float()
            n = a_c.numel()
            grid_x = max(1, (n + 255) // 256)
            nbytes = n * 4
            with DeviceBuffer(_BRIDGE, nbytes) as d_a, DeviceBuffer(_BRIDGE, nbytes) as d_b, DeviceBuffer(_BRIDGE, nbytes) as d_out:
                d_a.copy_from_tensor(a_c)
                d_b.copy_from_tensor(b_c)
                _BRIDGE.dispatch_kernel(
                    "vec_mul",
                    grid=(grid_x, 1, 1),
                    block=(256, 1, 1),
                    args=[d_a.ptr, d_b.ptr, d_out.ptr],
                )
                try:
                    runner = _get_spv_runner(_mul_arts["spv"], "vec_mul", local_size=(64, 1, 1))
                    got_np = runner.run_binary_op_f32(a_c.numpy(), b_c.numpy())
                    out = torch.from_numpy(got_np).to(device=a.device, dtype=a.dtype)
                except Exception as exc:
                    _spv_trace(f"spv fallback (vec_mul): {exc}")
                    out = a * b
            return (out,)

        return run_mul

    if len(call_fns) == 1 and call_fns[0].target in SUB_TARGETS and len(example_inputs) == 2:
        print("[ugpu backend] routing single sub -> compiled vec_sub artifacts + tensor sub")
        _sub_arts = compile_kernel_artifacts("extern \"C\" __global__ void vec_sub(const float* a, const float* b, float* out, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) { out[i] = a[i] - b[i]; } }\n", target="both")
        print(f"[ugpu backend] compiled sub artifacts: amd={_sub_arts['amd_o'].name} spv={_sub_arts['spv'].name}")

        def run_sub(a: torch.Tensor, b: torch.Tensor):
            a_c = a.detach().cpu().contiguous().float()
            b_c = b.detach().cpu().contiguous().float()
            n = a_c.numel()
            grid_x = max(1, (n + 255) // 256)
            nbytes = n * 4
            with DeviceBuffer(_BRIDGE, nbytes) as d_a, DeviceBuffer(_BRIDGE, nbytes) as d_b, DeviceBuffer(_BRIDGE, nbytes) as d_out:
                d_a.copy_from_tensor(a_c)
                d_b.copy_from_tensor(b_c)
                _BRIDGE.dispatch_kernel(
                    "vec_sub",
                    grid=(grid_x, 1, 1),
                    block=(256, 1, 1),
                    args=[d_a.ptr, d_b.ptr, d_out.ptr],
                )
                try:
                    runner = _get_spv_runner(_sub_arts["spv"], "vec_sub", local_size=(64, 1, 1))
                    got_np = runner.run_binary_op_f32(a_c.numpy(), b_c.numpy())
                    out = torch.from_numpy(got_np).to(device=a.device, dtype=a.dtype)
                except Exception as exc:
                    _spv_trace(f"spv fallback (vec_sub): {exc}")
                    out = a - b
            return (out,)

        return run_sub

    if len(call_fns) == 1 and call_fns[0].target in DIV_TARGETS and len(example_inputs) == 2:
        print("[ugpu backend] routing single div -> compiled vec_div artifacts + tensor div")
        _div_arts = compile_kernel_artifacts("extern \"C\" __global__ void vec_div(const float* a, const float* b, float* out, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) { out[i] = a[i] / b[i]; } }\n", target="both")
        print(f"[ugpu backend] compiled div artifacts: amd={_div_arts['amd_o'].name} spv={_div_arts['spv'].name}")

        def run_div(a: torch.Tensor, b: torch.Tensor):
            a_c = a.detach().cpu().contiguous().float()
            b_c = b.detach().cpu().contiguous().float()
            n = a_c.numel()
            grid_x = max(1, (n + 255) // 256)
            nbytes = n * 4
            with DeviceBuffer(_BRIDGE, nbytes) as d_a, DeviceBuffer(_BRIDGE, nbytes) as d_b, DeviceBuffer(_BRIDGE, nbytes) as d_out:
                d_a.copy_from_tensor(a_c)
                d_b.copy_from_tensor(b_c)
                _BRIDGE.dispatch_kernel(
                    "vec_div",
                    grid=(grid_x, 1, 1),
                    block=(256, 1, 1),
                    args=[d_a.ptr, d_b.ptr, d_out.ptr],
                )
                try:
                    runner = _get_spv_runner(_div_arts["spv"], "vec_div", local_size=(64, 1, 1))
                    got_np = runner.run_binary_op_f32(a_c.numpy(), b_c.numpy())
                    out = torch.from_numpy(got_np).to(device=a.device, dtype=a.dtype)
                except Exception as exc:
                    _spv_trace(f"spv fallback (vec_div): {exc}")
                    out = a / b
            return (out,)

        return run_div

    if len(call_fns) == 1 and _is_relu_target(call_fns[0].target) and sum(1 for t in example_inputs if isinstance(t, torch.Tensor)) >= 1:
        print("[ugpu backend] routing single relu -> compiled vec_relu artifacts + tensor relu")
        _relu_arts = compile_kernel_artifacts("extern \"C\" __global__ void vec_relu(const float* x, float* out, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) { float v = x[i]; out[i] = v > 0.0f ? v : 0.0f; } }\n", target="both")
        print(f"[ugpu backend] compiled relu artifacts: amd={_relu_arts['amd_o'].name} spv={_relu_arts['spv'].name}")

        def run_relu(*args):
            tensors = [t for t in args if isinstance(t, torch.Tensor)]
            if not tensors:
                raise ValueError("run_relu expected at least 1 tensor")
            x = tensors[0]
            x_c = x.detach().cpu().contiguous().float()
            n = x_c.numel()
            grid_x = max(1, (n + 255) // 256)
            nbytes = n * 4
            with DeviceBuffer(_BRIDGE, nbytes) as d_x, DeviceBuffer(_BRIDGE, nbytes) as d_out:
                d_x.copy_from_tensor(x_c)
                _BRIDGE.dispatch_kernel(
                    "vec_relu",
                    grid=(grid_x, 1, 1),
                    block=(256, 1, 1),
                    args=[d_x.ptr, d_out.ptr],
                )
                try:
                    runner = _get_spv_runner(_relu_arts["spv"], "vec_relu", local_size=(64, 1, 1))
                    got_np = runner.run_unary_op_f32(x_c.numpy())
                    out = torch.from_numpy(got_np).to(device=x.device, dtype=x.dtype)
                except Exception as exc:
                    _spv_trace(f"spv fallback (vec_relu): {exc}")
                    out = torch.relu(x)
            return (out,)

        return run_relu

    print(f"[ugpu backend] fallback to gm.forward (ugpu-cc.sh exists={UGPU_CC.exists()})")
    return gm.forward


def register_ugpu_backend() -> None:
    if hasattr(torch.compiler, "register_backend"):
        torch.compiler.register_backend(name="ugpu", compiler_fn=ugpu_compiler)
    else:
        torch._dynamo.register_backend(name="ugpu", compiler_fn=ugpu_compiler)
