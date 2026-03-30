import argparse
import platform
import time

import torch
import torch.nn as nn


try:
    import intel_extension_for_pytorch as _ipex  # noqa: F401
    IPEX_LOADED = True
    IPEX_IMPORT_ERROR = None
except Exception as exc:
    IPEX_LOADED = False
    IPEX_IMPORT_ERROR = str(exc)


def backend_available(name: str) -> bool:
    if name == "xpu":
        return hasattr(torch, "xpu") and torch.xpu.is_available()
    if name == "cuda":
        return torch.cuda.is_available()
    if name == "cpu":
        return True
    return False


def select_device(requested: str) -> torch.device:
    if requested == "auto":
        if backend_available("xpu"):
            return torch.device("xpu")
        if backend_available("cuda"):
            return torch.device("cuda")
        return torch.device("cpu")

    if not backend_available(requested):
        raise RuntimeError(f"Requested device '{requested}' is not available.")

    return torch.device(requested)


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "xpu" and hasattr(torch, "xpu"):
        try:
            torch.xpu.synchronize(device)
        except TypeError:
            torch.xpu.synchronize()


def reset_peak_memory(device: torch.device) -> None:
    try:
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        elif device.type == "xpu" and hasattr(torch, "xpu") and hasattr(torch.xpu, "reset_peak_memory_stats"):
            torch.xpu.reset_peak_memory_stats()
    except Exception:
        pass


def peak_memory_mb(device: torch.device):
    try:
        if device.type == "cuda":
            return torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        if device.type == "xpu" and hasattr(torch, "xpu") and hasattr(torch.xpu, "max_memory_allocated"):
            return torch.xpu.max_memory_allocated() / (1024 ** 2)
    except Exception:
        return None
    return None


def device_name(device: torch.device) -> str:
    try:
        if device.type == "cuda":
            return torch.cuda.get_device_name(device)
        if device.type == "xpu" and hasattr(torch, "xpu") and hasattr(torch.xpu, "get_device_name"):
            return torch.xpu.get_device_name(device)
    except Exception:
        pass
    return device.type.upper()


def run_matmul_test(device: torch.device, size: int, steps: int):
    a = torch.randn(size, size, device=device)
    b = torch.randn(size, size, device=device)

    for _ in range(3):
        a = torch.tanh((a @ b) / size**0.5)
    synchronize(device)

    reset_peak_memory(device)
    start = time.perf_counter()
    for _ in range(steps):
        a = torch.tanh((a @ b) / size**0.5)
    synchronize(device)
    elapsed = time.perf_counter() - start

    checksum = float(a.mean().item())
    return elapsed, checksum, peak_memory_mb(device)


def run_training_test(device: torch.device, batch_size: int, steps: int, width: int):
    model = nn.Sequential(
        nn.Linear(width, width * 2),
        nn.ReLU(),
        nn.Linear(width * 2, width),
        nn.ReLU(),
        nn.Linear(width, 3),
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()

    x = torch.randn(batch_size, width, device=device)
    y = torch.randn(batch_size, 3, device=device)

    for _ in range(3):
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
    synchronize(device)

    reset_peak_memory(device)
    start = time.perf_counter()
    last_loss = None
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        pred = model(x)
        loss = criterion(pred, y)
        loss.backward()
        optimizer.step()
        last_loss = float(loss.item())
    synchronize(device)
    elapsed = time.perf_counter() - start

    samples_per_sec = (batch_size * steps) / elapsed if elapsed > 0 else 0.0
    return elapsed, last_loss, samples_per_sec, peak_memory_mb(device)


def main():
    parser = argparse.ArgumentParser(
        description="Smoke test GPU/XPU execution before training."
    )
    parser.add_argument("--device", choices=["auto", "xpu", "cuda", "cpu"], default="auto")
    parser.add_argument("--matmul-size", type=int, default=2048,
                        help="Square matrix size for the tensor benchmark.")
    parser.add_argument("--matmul-steps", type=int, default=20,
                        help="Iterations for the tensor benchmark.")
    parser.add_argument("--train-steps", type=int, default=50,
                        help="Mini training iterations for forward/backward test.")
    parser.add_argument("--batch-size", type=int, default=256,
                        help="Batch size for the mini training test.")
    parser.add_argument("--width", type=int, default=512,
                        help="Hidden width for the mini training model.")
    parser.add_argument("--require-accelerator", action="store_true",
                        help="Exit with code 1 if the selected device falls back to CPU.")
    args = parser.parse_args()

    print("=" * 68)
    print("PyTorch accelerator smoke test")
    print("=" * 68)
    print(f"Python         : {platform.python_version()}")
    print(f"PyTorch        : {torch.__version__}")
    print(f"IPEX loaded    : {IPEX_LOADED}")
    if not IPEX_LOADED and IPEX_IMPORT_ERROR:
        print(f"IPEX import    : {IPEX_IMPORT_ERROR}")
    print(f"CUDA available : {torch.cuda.is_available()}")
    print(f"XPU available  : {hasattr(torch, 'xpu') and torch.xpu.is_available()}")

    device = select_device(args.device)
    print(f"Selected device: {device}")
    print(f"Device name    : {device_name(device)}")

    if args.require_accelerator and device.type == "cpu":
        raise SystemExit("No GPU/XPU accelerator detected. Exiting because --require-accelerator was set.")

    print("\n[1/2] Tensor benchmark")
    matmul_elapsed, checksum, matmul_peak_mb = run_matmul_test(
        device=device,
        size=args.matmul_size,
        steps=args.matmul_steps,
    )
    print(f"Matrix size    : {args.matmul_size} x {args.matmul_size}")
    print(f"Steps          : {args.matmul_steps}")
    print(f"Elapsed        : {matmul_elapsed:.3f} s")
    print(f"Checksum       : {checksum:.6f}")
    if matmul_peak_mb is not None:
        print(f"Peak memory    : {matmul_peak_mb:.1f} MB")

    print("\n[2/2] Mini training benchmark")
    train_elapsed, last_loss, samples_per_sec, train_peak_mb = run_training_test(
        device=device,
        batch_size=args.batch_size,
        steps=args.train_steps,
        width=args.width,
    )
    print(f"Batch size     : {args.batch_size}")
    print(f"Width          : {args.width}")
    print(f"Steps          : {args.train_steps}")
    print(f"Elapsed        : {train_elapsed:.3f} s")
    print(f"Final loss     : {last_loss:.6f}")
    print(f"Throughput     : {samples_per_sec:.1f} samples/s")
    if train_peak_mb is not None:
        print(f"Peak memory    : {train_peak_mb:.1f} MB")

    if device.type == "cpu":
        print("\nResult         : Script ran, but only on CPU. Training will not use a GPU.")
    else:
        print(f"\nResult         : Success. {device.type.upper()} ran tensor ops and backprop correctly.")


if __name__ == "__main__":
    main()
