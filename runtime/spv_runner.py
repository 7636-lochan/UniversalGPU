import ctypes
from pathlib import Path
import numpy as np

_CL_SUCCESS = 0
_CL_DEVICE_TYPE_ALL = 0xFFFFFFFF
_CL_MEM_READ_ONLY = 1 << 2
_CL_MEM_WRITE_ONLY = 1 << 1
_CL_MEM_COPY_HOST_PTR = 1 << 5
_CL_PROGRAM_BUILD_LOG = 0x1183

_libcl = ctypes.CDLL("libOpenCL.so.1")

_platform_id = ctypes.c_void_p
_device_id = ctypes.c_void_p
_context = ctypes.c_void_p
_command_queue = ctypes.c_void_p
_program = ctypes.c_void_p
_kernel = ctypes.c_void_p
_mem = ctypes.c_void_p

_libcl.clGetPlatformIDs.argtypes = [ctypes.c_uint, ctypes.POINTER(_platform_id), ctypes.POINTER(ctypes.c_uint)]
_libcl.clGetPlatformIDs.restype = ctypes.c_int

_libcl.clGetDeviceIDs.argtypes = [_platform_id, ctypes.c_ulong, ctypes.c_uint, ctypes.POINTER(_device_id), ctypes.POINTER(ctypes.c_uint)]
_libcl.clGetDeviceIDs.restype = ctypes.c_int

_libcl.clCreateContext.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.POINTER(_device_id), ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
_libcl.clCreateContext.restype = _context

_libcl.clCreateCommandQueueWithProperties.argtypes = [_context, _device_id, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
_libcl.clCreateCommandQueueWithProperties.restype = _command_queue

_libcl.clCreateProgramWithIL.argtypes = [_context, ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_int)]
_libcl.clCreateProgramWithIL.restype = _program

_libcl.clBuildProgram.argtypes = [_program, ctypes.c_uint, ctypes.POINTER(_device_id), ctypes.c_char_p, ctypes.c_void_p, ctypes.c_void_p]
_libcl.clBuildProgram.restype = ctypes.c_int

_libcl.clGetProgramBuildInfo.argtypes = [_program, _device_id, ctypes.c_uint, ctypes.c_size_t, ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
_libcl.clGetProgramBuildInfo.restype = ctypes.c_int

_libcl.clCreateKernel.argtypes = [_program, ctypes.c_char_p, ctypes.POINTER(ctypes.c_int)]
_libcl.clCreateKernel.restype = _kernel

_libcl.clCreateBuffer.argtypes = [_context, ctypes.c_ulong, ctypes.c_size_t, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
_libcl.clCreateBuffer.restype = _mem

_libcl.clSetKernelArg.argtypes = [_kernel, ctypes.c_uint, ctypes.c_size_t, ctypes.c_void_p]
_libcl.clSetKernelArg.restype = ctypes.c_int

_libcl.clEnqueueNDRangeKernel.argtypes = [
    _command_queue,
    _kernel,
    ctypes.c_uint,
    ctypes.POINTER(ctypes.c_size_t),
    ctypes.POINTER(ctypes.c_size_t),
    ctypes.POINTER(ctypes.c_size_t),
    ctypes.c_uint,
    ctypes.c_void_p,
    ctypes.c_void_p,
]
_libcl.clEnqueueNDRangeKernel.restype = ctypes.c_int

_libcl.clEnqueueReadBuffer.argtypes = [
    _command_queue,
    _mem,
    ctypes.c_uint,
    ctypes.c_size_t,
    ctypes.c_size_t,
    ctypes.c_void_p,
    ctypes.c_uint,
    ctypes.c_void_p,
    ctypes.c_void_p,
]
_libcl.clEnqueueReadBuffer.restype = ctypes.c_int

_libcl.clEnqueueWriteBuffer.argtypes = [
    _command_queue,
    _mem,
    ctypes.c_uint,
    ctypes.c_size_t,
    ctypes.c_size_t,
    ctypes.c_void_p,
    ctypes.c_uint,
    ctypes.c_void_p,
    ctypes.c_void_p,
]
_libcl.clEnqueueWriteBuffer.restype = ctypes.c_int

_libcl.clFinish.argtypes = [_command_queue]
_libcl.clFinish.restype = ctypes.c_int

_libcl.clReleaseMemObject.argtypes = [_mem]
_libcl.clReleaseKernel.argtypes = [_kernel]
_libcl.clReleaseProgram.argtypes = [_program]
_libcl.clReleaseCommandQueue.argtypes = [_command_queue]
_libcl.clReleaseContext.argtypes = [_context]


def _check(err: int, msg: str) -> None:
    if err != _CL_SUCCESS:
        raise RuntimeError(f"OpenCL error {err} during {msg}")


class SpirvProgramRunner:
    def __init__(self, spv_path: str | Path, kernel_name: str, local_size: tuple[int, int, int] = (64, 1, 1)):
        self.spv_path = Path(spv_path)
        self.kernel_name = kernel_name
        self.local_size = local_size

        num_platforms = ctypes.c_uint(0)
        _check(_libcl.clGetPlatformIDs(0, None, ctypes.byref(num_platforms)), "clGetPlatformIDs(count)")
        if num_platforms.value == 0:
            raise RuntimeError("No OpenCL platform found")
        platforms = (_platform_id * num_platforms.value)()
        _check(_libcl.clGetPlatformIDs(num_platforms.value, platforms, None), "clGetPlatformIDs(list)")

        chosen_platform = None
        chosen_device = None
        for plat in platforms:
            dev_count = ctypes.c_uint(0)
            if _libcl.clGetDeviceIDs(plat, _CL_DEVICE_TYPE_ALL, 0, None, ctypes.byref(dev_count)) == _CL_SUCCESS and dev_count.value > 0:
                devs = (_device_id * dev_count.value)()
                if _libcl.clGetDeviceIDs(plat, _CL_DEVICE_TYPE_ALL, dev_count.value, devs, None) == _CL_SUCCESS:
                    chosen_platform = plat
                    chosen_device = devs[0]
                    break

        if chosen_device is None:
            raise RuntimeError("No OpenCL device found")

        err = ctypes.c_int(0)
        dev_arr = (_device_id * 1)(chosen_device)
        self.ctx = _libcl.clCreateContext(None, 1, dev_arr, None, None, ctypes.byref(err))
        _check(err.value, "clCreateContext")

        self.queue = _libcl.clCreateCommandQueueWithProperties(self.ctx, chosen_device, None, ctypes.byref(err))
        _check(err.value, "clCreateCommandQueueWithProperties")

        il_bytes = self.spv_path.read_bytes()
        il_buf = (ctypes.c_ubyte * len(il_bytes)).from_buffer_copy(il_bytes)
        self.program = _libcl.clCreateProgramWithIL(self.ctx, il_buf, len(il_bytes), ctypes.byref(err))
        _check(err.value, "clCreateProgramWithIL")

        build_rc = _libcl.clBuildProgram(self.program, 1, dev_arr, None, None, None)
        if build_rc != _CL_SUCCESS:
            log_size = ctypes.c_size_t(0)
            _libcl.clGetProgramBuildInfo(self.program, chosen_device, _CL_PROGRAM_BUILD_LOG, 0, None, ctypes.byref(log_size))
            log_buf = ctypes.create_string_buffer(max(1, log_size.value))
            _libcl.clGetProgramBuildInfo(self.program, chosen_device, _CL_PROGRAM_BUILD_LOG, log_size.value, log_buf, None)
            raise RuntimeError(f"clBuildProgram failed ({build_rc}): {log_buf.value.decode('utf-8', errors='replace')}")

        self.kernel = _libcl.clCreateKernel(self.program, self.kernel_name.encode("utf-8"), ctypes.byref(err))
        _check(err.value, f"clCreateKernel({self.kernel_name})")
        self._buf_pool: dict[tuple[str, int], _mem] = {}

    def _get_pooled_buffer(self, slot: str, nbytes: int, flags: int, host_ptr=None) -> _mem:
        key = (slot, int(nbytes))
        pooled = self._buf_pool.get(key)
        if pooled is not None:
            if host_ptr is not None and int(nbytes) > 0:
                _check(
                    _libcl.clEnqueueWriteBuffer(
                        self.queue, pooled, 0, 0, int(nbytes), host_ptr, 0, None, None
                    ),
                    f"clEnqueueWriteBuffer({slot})",
                )
            return pooled

        err = ctypes.c_int(0)
        eff_flags = flags | (_CL_MEM_COPY_HOST_PTR if host_ptr is not None and int(nbytes) > 0 else 0)
        buf = _libcl.clCreateBuffer(self.ctx, eff_flags, max(1, int(nbytes)), host_ptr, ctypes.byref(err))
        _check(err.value, f"clCreateBuffer({slot})")
        self._buf_pool[key] = buf
        return buf

    def clear_buffer_pool(self) -> None:
        pool = getattr(self, "_buf_pool", None)
        if not pool:
            return
        for buf in pool.values():
            if buf:
                _libcl.clReleaseMemObject(buf)
        pool.clear()

    def run_binary_op_f32(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        a_f32 = np.ascontiguousarray(a, dtype=np.float32).ravel()
        b_f32 = np.ascontiguousarray(b, dtype=np.float32).ravel()
        if a_f32.shape != b_f32.shape:
            raise ValueError(f"Shape mismatch: {a_f32.shape} vs {b_f32.shape}")

        n = int(a_f32.size)
        nbytes = max(4, n * 4)

        buf_a = self._get_pooled_buffer("bin_a", nbytes, _CL_MEM_READ_ONLY, a_f32.ctypes.data_as(ctypes.c_void_p))
        buf_b = self._get_pooled_buffer("bin_b", nbytes, _CL_MEM_READ_ONLY, b_f32.ctypes.data_as(ctypes.c_void_p))
        buf_out = self._get_pooled_buffer("bin_out", nbytes, _CL_MEM_WRITE_ONLY, None)

        try:
            arg_a = _mem(buf_a)
            arg_b = _mem(buf_b)
            arg_out = _mem(buf_out)
            n_u64 = ctypes.c_uint64(n)
            _check(_libcl.clSetKernelArg(self.kernel, 0, ctypes.sizeof(_mem), ctypes.byref(arg_a)), "clSetKernelArg(0)")
            _check(_libcl.clSetKernelArg(self.kernel, 1, ctypes.sizeof(_mem), ctypes.byref(arg_b)), "clSetKernelArg(1)")
            _check(_libcl.clSetKernelArg(self.kernel, 2, ctypes.sizeof(_mem), ctypes.byref(arg_out)), "clSetKernelArg(2)")
            _check(_libcl.clSetKernelArg(self.kernel, 3, ctypes.sizeof(ctypes.c_uint64), ctypes.byref(n_u64)), "clSetKernelArg(3)")

            lx, ly, lz = self.local_size
            gx = max(lx, ((max(1, n) + lx - 1) // lx) * lx)
            global_work_size = (ctypes.c_size_t * 3)(gx, 1, 1)
            local_work_size = (ctypes.c_size_t * 3)(lx, ly, lz)

            _check(
                _libcl.clEnqueueNDRangeKernel(self.queue, self.kernel, 3, None, global_work_size, local_work_size, 0, None, None),
                "clEnqueueNDRangeKernel",
            )

            out_f32 = np.empty(n, dtype=np.float32)
            _check(
                _libcl.clEnqueueReadBuffer(self.queue, buf_out, 1, 0, nbytes, out_f32.ctypes.data_as(ctypes.c_void_p), 0, None, None),
                "clEnqueueReadBuffer",
            )
            _check(_libcl.clFinish(self.queue), "clFinish")
            return out_f32.reshape(a.shape)
        finally:
            pass

    def run_mul_add_f32(self, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
        a_f32 = np.ascontiguousarray(a, dtype=np.float32).ravel()
        b_f32 = np.ascontiguousarray(b, dtype=np.float32).ravel()
        c_f32 = np.ascontiguousarray(c, dtype=np.float32).ravel()
        if not (a_f32.shape == b_f32.shape == c_f32.shape):
            raise ValueError(f"Shape mismatch: {a_f32.shape}, {b_f32.shape}, {c_f32.shape}")

        n = int(a_f32.size)
        nbytes = max(4, n * 4)

        buf_a = self._get_pooled_buffer("ma_a", nbytes, _CL_MEM_READ_ONLY, a_f32.ctypes.data_as(ctypes.c_void_p))
        buf_b = self._get_pooled_buffer("ma_b", nbytes, _CL_MEM_READ_ONLY, b_f32.ctypes.data_as(ctypes.c_void_p))
        buf_c = self._get_pooled_buffer("ma_c", nbytes, _CL_MEM_READ_ONLY, c_f32.ctypes.data_as(ctypes.c_void_p))
        buf_out = self._get_pooled_buffer("ma_out", nbytes, _CL_MEM_WRITE_ONLY, None)

        try:
            arg_a = _mem(buf_a)
            arg_b = _mem(buf_b)
            arg_c = _mem(buf_c)
            arg_out = _mem(buf_out)
            n_u64 = ctypes.c_uint64(n)

            _check(_libcl.clSetKernelArg(self.kernel, 0, ctypes.sizeof(_mem), ctypes.byref(arg_a)), "clSetKernelArg(0)")
            _check(_libcl.clSetKernelArg(self.kernel, 1, ctypes.sizeof(_mem), ctypes.byref(arg_b)), "clSetKernelArg(1)")
            _check(_libcl.clSetKernelArg(self.kernel, 2, ctypes.sizeof(_mem), ctypes.byref(arg_c)), "clSetKernelArg(2)")
            _check(_libcl.clSetKernelArg(self.kernel, 3, ctypes.sizeof(_mem), ctypes.byref(arg_out)), "clSetKernelArg(3)")
            _check(_libcl.clSetKernelArg(self.kernel, 4, ctypes.sizeof(ctypes.c_uint64), ctypes.byref(n_u64)), "clSetKernelArg(4)")

            lx, ly, lz = self.local_size
            gx = max(lx, ((max(1, n) + lx - 1) // lx) * lx)
            global_work_size = (ctypes.c_size_t * 3)(gx, 1, 1)
            local_work_size = (ctypes.c_size_t * 3)(lx, ly, lz)

            _check(
                _libcl.clEnqueueNDRangeKernel(self.queue, self.kernel, 3, None, global_work_size, local_work_size, 0, None, None),
                "clEnqueueNDRangeKernel",
            )

            out_f32 = np.empty(n, dtype=np.float32)
            _check(
                _libcl.clEnqueueReadBuffer(self.queue, buf_out, 1, 0, nbytes, out_f32.ctypes.data_as(ctypes.c_void_p), 0, None, None),
                "clEnqueueReadBuffer",
            )
            _check(_libcl.clFinish(self.queue), "clFinish")
            return out_f32.reshape(a.shape)
        finally:
            pass


    def run_unary_op_f32(self, x: np.ndarray) -> np.ndarray:
        x_f32 = np.ascontiguousarray(x, dtype=np.float32).ravel()
        n = int(x_f32.size)
        nbytes = max(4, n * 4)

        buf_x = self._get_pooled_buffer("un_x", nbytes, _CL_MEM_READ_ONLY, x_f32.ctypes.data_as(ctypes.c_void_p))
        buf_out = self._get_pooled_buffer("un_out", nbytes, _CL_MEM_WRITE_ONLY, None)

        try:
            arg_x = _mem(buf_x)
            arg_out = _mem(buf_out)
            n_u64 = ctypes.c_uint64(n)
            _check(_libcl.clSetKernelArg(self.kernel, 0, ctypes.sizeof(_mem), ctypes.byref(arg_x)), "clSetKernelArg(0)")
            _check(_libcl.clSetKernelArg(self.kernel, 1, ctypes.sizeof(_mem), ctypes.byref(arg_out)), "clSetKernelArg(1)")
            _check(_libcl.clSetKernelArg(self.kernel, 2, ctypes.sizeof(ctypes.c_uint64), ctypes.byref(n_u64)), "clSetKernelArg(2)")

            lx, ly, lz = self.local_size
            gx = max(lx, ((max(1, n) + lx - 1) // lx) * lx)
            global_work_size = (ctypes.c_size_t * 3)(gx, 1, 1)
            local_work_size = (ctypes.c_size_t * 3)(lx, ly, lz)

            _check(
                _libcl.clEnqueueNDRangeKernel(self.queue, self.kernel, 3, None, global_work_size, local_work_size, 0, None, None),
                "clEnqueueNDRangeKernel",
            )

            out_f32 = np.empty(n, dtype=np.float32)
            _check(
                _libcl.clEnqueueReadBuffer(self.queue, buf_out, 1, 0, nbytes, out_f32.ctypes.data_as(ctypes.c_void_p), 0, None, None),
                "clEnqueueReadBuffer",
            )
            _check(_libcl.clFinish(self.queue), "clFinish")
            return out_f32.reshape(x.shape)
        finally:
            pass

    def close(self) -> None:
        self.clear_buffer_pool()
        if getattr(self, "kernel", None):
            _libcl.clReleaseKernel(self.kernel)
            self.kernel = None
        if getattr(self, "program", None):
            _libcl.clReleaseProgram(self.program)
            self.program = None
        if getattr(self, "queue", None):
            _libcl.clReleaseCommandQueue(self.queue)
            self.queue = None
        if getattr(self, "ctx", None):
            _libcl.clReleaseContext(self.ctx)
            self.ctx = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
