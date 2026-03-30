import argparse
import platform
import time

import torch

import config
from model import ComptonSourceLocaliser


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


def make_padding_mask(batch_size: int, n_events: int, min_valid_events: int) -> torch.Tensor:
    valid_counts = torch.randint(min_valid_events, n_events + 1, (batch_size,))
    padding_mask = torch.ones(batch_size, n_events, dtype=torch.bool)
    for idx, count in enumerate(valid_counts.tolist()):
        padding_mask[idx, :count] = False
    return padding_mask


def main():
    parser = argparse.ArgumentParser(
        description="Tiny project smoke test for the Compton model with synthetic data."
    )
    parser.add_argument("--device", choices=["auto", "xpu", "cuda", "cpu"], default="auto")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--events", type=int, default=24,
                        help="Synthetic events per scene. Keep <= config.MAX_EVENTS_PER_SCENE for realism.")
    parser.add_argument("--steps", type=int, default=3,
                        help="How many optimizer steps to run.")
    parser.add_argument("--require-accelerator", action="store_true",
                        help="Exit with code 1 if the selected device falls back to CPU.")
    args = parser.parse_args()

    if args.events < 4:
        raise SystemExit("--events must be at least 4.")
    if args.events > config.MAX_EVENTS_PER_SCENE:
        raise SystemExit(
            f"--events must be <= config.MAX_EVENTS_PER_SCENE ({config.MAX_EVENTS_PER_SCENE})."
        )

    device = select_device(args.device)
    if args.require_accelerator and device.type == "cpu":
        raise SystemExit("No GPU/XPU accelerator detected. Exiting because --require-accelerator was set.")

    print("=" * 68)
    print("Small project smoke test")
    print("=" * 68)
    print(f"Python         : {platform.python_version()}")
    print(f"PyTorch        : {torch.__version__}")
    print(f"IPEX loaded    : {IPEX_LOADED}")
    if not IPEX_LOADED and IPEX_IMPORT_ERROR:
        print(f"IPEX import    : {IPEX_IMPORT_ERROR}")
    print(f"Config device  : {config.DEVICE}")
    print(f"Selected device: {device}")
    print(f"Batch size     : {args.batch_size}")
    print(f"Events/scene   : {args.events}")
    print(f"Input features : {config.N_INPUT_FEATURES}")
    print(f"Max sources    : {config.MAX_SOURCES}")

    model = ComptonSourceLocaliser().to(device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    events = torch.randn(args.batch_size, args.events, config.N_INPUT_FEATURES, device=device)
    padding_mask = make_padding_mask(args.batch_size, args.events, min_valid_events=max(2, args.events // 2)).to(device)

    start = time.perf_counter()
    last_loss = None
    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        pred_heatmap, pred_coords_and_conf, pred_count_logits = model(events, padding_mask)

        # Lightweight dummy objective that touches all output heads.
        loss = (
            pred_heatmap.square().mean()
            + pred_coords_and_conf.square().mean()
            + pred_count_logits.square().mean()
        )

        loss.backward()
        optimizer.step()
        last_loss = float(loss.item())
        print(f"Step {step:02d}       : loss={last_loss:.6f}")

    synchronize(device)
    elapsed = time.perf_counter() - start

    print("\nOutput shapes")
    print(f"Heatmap        : {tuple(pred_heatmap.shape)}")
    print(f"Coords+conf    : {tuple(pred_coords_and_conf.shape)}")
    print(f"Count logits   : {tuple(pred_count_logits.shape)}")
    print(f"Elapsed        : {elapsed:.3f} s")

    if device.type == "cpu":
        print("\nResult         : Model path works, but it ran on CPU.")
    else:
        print(f"\nResult         : Success. The real project model ran on {device.type.upper()} with backprop.")


if __name__ == "__main__":
    main()
