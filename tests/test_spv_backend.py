import time
import torch
from runtime.ugpu_torch_backend import register_ugpu_backend, _BRIDGE


def _bench_route(name: str, fn, inputs, ref_fn, tol: float = 1e-5):
    t0 = time.perf_counter()
    cold_out = fn(*inputs)
    cold_ms = (time.perf_counter() - t0) * 1000.0

    active_after_cold = _BRIDGE._rt.ugpu_active_alloc_count()
    assert active_after_cold == 0, f"{name}: leaked {active_after_cold} allocs after cold run"

    ref_out = ref_fn(*inputs)
    max_err = float((cold_out - ref_out).abs().max().item())
    assert max_err <= tol, f"{name}: max_err {max_err} exceeded tol {tol}"

    iters = 20
    t1 = time.perf_counter()
    warm_out = None
    for _ in range(iters):
        warm_out = fn(*inputs)
        assert _BRIDGE._rt.ugpu_active_alloc_count() == 0
    warm_ms = ((time.perf_counter() - t1) / iters) * 1000.0

    warm_err = float((warm_out - ref_out).abs().max().item())
    assert warm_err <= tol, f"{name}: warm max_err {warm_err} exceeded tol {tol}"

    last_kernel = (_BRIDGE._last_launch_info or {}).get("kernel")
    print(
        f"[PASS] {name:<16} | kernel={str(last_kernel):<10} | "
        f"cold={cold_ms:7.2f} ms | warm={warm_ms:6.3f} ms | max_err={max_err:.2e}"
    )


def main():
    torch.manual_seed(0)
    register_ugpu_backend()

    a_1d = torch.randn(130, dtype=torch.float32)
    b_1d = torch.randn(130, dtype=torch.float32)

    fn_add = torch.compile(lambda x, y: x + y, backend="ugpu")
    fn_mul = torch.compile(lambda x, y: x * y, backend="ugpu")
    fn_sub = torch.compile(lambda x, y: x - y, backend="ugpu")
    fn_div = torch.compile(lambda x, y: x / y, backend="ugpu")
    fn_relu = torch.compile(lambda x: torch.relu(x), backend="ugpu")
    fn_add_relu = torch.compile(lambda x, y: torch.relu(x + y), backend="ugpu")
    fn_mul_add = torch.compile(lambda x, y, z: (x * y) + z, backend="ugpu")
    fn_mm_add = torch.compile(lambda u, v, w: (u @ v) + w, backend="ugpu")
    fn_mm_relu = torch.compile(lambda u, v, w: torch.relu((u @ v) + w), backend="ugpu")

    _bench_route("add (130,)", fn_add, (a_1d, b_1d), lambda x, y: x + y)
    _bench_route("mul (130,)", fn_mul, (a_1d, b_1d), lambda x, y: x * y)
    _bench_route("sub (130,)", fn_sub, (a_1d, b_1d), lambda x, y: x - y)
    _bench_route("div (130,)", fn_div, (a_1d, b_1d.abs() + 1.0), lambda x, y: x / y)
    _bench_route("relu (130,)", fn_relu, (a_1d,), lambda x: torch.relu(x))
    _bench_route("add+relu (130,)", fn_add_relu, (a_1d, b_1d), lambda x, y: torch.relu(x + y))
    _bench_route("mul+add (130,)", fn_mul_add, (a_1d, b_1d, a_1d), lambda x, y, z: (x * y) + z)

    x_2d = torch.randn(7, 13, dtype=torch.float32)
    y_2d = torch.randn(13, 9, dtype=torch.float32)
    bias_2d = torch.randn(7, 9, dtype=torch.float32)

    _bench_route(
        "mm+add 7x13x9",
        fn_mm_add,
        (x_2d, y_2d, bias_2d),
        lambda u, v, w: (u @ v) + w,
    )
    _bench_route(
        "mm+add+relu 7x13x9",
        fn_mm_relu,
        (x_2d, y_2d, bias_2d),
        lambda u, v, w: torch.relu((u @ v) + w),
    )

    print("All SPV backend checks passed.")


if __name__ == "__main__":
    main()
