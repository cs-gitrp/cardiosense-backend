"""Kaggle TPU probe: is PyTorch/XLA there, how fast does our largest model train per chip, and can each of the 8
chips run its own process (one seed per chip)? Synthetic data only; a few minutes of TPU time."""
import glob
import os
import sys
import time

print("python", sys.version.split()[0], flush=True)
import torch  # noqa: E402

print("torch", torch.__version__, flush=True)
try:
    import torch_xla
    import torch_xla.core.xla_model as xm
    print("torch_xla", torch_xla.__version__, flush=True)
except Exception as e:  # report, then stop: nothing else to learn
    print("NO_TORCH_XLA", repr(e), flush=True)
    sys.exit(0)

CODE = os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/cardiosense_ml/__init__.py", recursive=True)[0]))
sys.path.insert(0, CODE)


def bench(index=0, steps=40, quiet=False):
    import torch.nn.functional as F

    import torch_xla.core.xla_model as xm

    from cardiosense_ml.nn.models import build

    dev = xm.xla_device()
    torch.manual_seed(index)
    m = build("xresnet1d101", 71).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    x = torch.randn(128, 12, 250, device=dev)
    y = (torch.rand(128, 71, device=dev) < 0.1).float()
    times = []
    for i in range(steps):
        t = time.time()
        loss = F.binary_cross_entropy_with_logits(m(x), y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        xm.optimizer_step(opt)
        opt.zero_grad()
        xm.mark_step()
        xm.wait_device_ops()
        times.append(time.time() - t)
    m.eval()
    with torch.no_grad():
        xe = torch.randn(256, 12, 250, device=dev)
        t = time.time()
        for _ in range(10):
            z = m(xe)
            xm.mark_step()
        xm.wait_device_ops()
        ev = (time.time() - t) / 10
    msg = (f"[proc {index} {dev}] first step {times[0]:.1f}s (compile), steady train step "
           f"{sum(times[10:]) / len(times[10:]) * 1000:.0f} ms/batch128, eval {ev * 1000:.0f} ms/batch256, "
           f"loss {float(loss.cpu()):.4f}")
    print(msg, flush=True)


print("devices", xm.get_xla_supported_devices(), flush=True)
t0 = time.time()
bench(0)
print(f"single-process total {time.time() - t0:.0f}s", flush=True)
try:
    import torch_xla.distributed.xla_multiprocessing as xmp

    t0 = time.time()
    xmp.spawn(bench, args=(25,))
    print(f"multi-process total {time.time() - t0:.0f}s", flush=True)
except Exception as e:
    print("MULTIPROCESS_FAILED", repr(e), flush=True)
print("PROBE_DONE", flush=True)
