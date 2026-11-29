"""Which GPU a run uses, and the few things that differ between them.

The runners were written on Apple's GPU and named it everywhere. This is the
one place that knows there is more than one: an NVIDIA card (CUDA) if there
is one, else Apple's (MPS), else the CPU. `LSH_DEVICE=cuda|mps|cpu` overrides.

Import it after ltx25 has set the allocator limits: it imports torch.
"""
import os
import resource
import subprocess
import sys

import torch

GB = 2**30
LABELS = {"cuda": "CUDA", "mps": "MPS", "cpu": "CPU"}


def choose(asked, cuda, mps):
    """The device name: what was asked for if this machine has it, else the best it has."""
    have = {"cuda": cuda, "mps": mps, "cpu": True}
    if asked:
        asked = asked.strip().lower()
        if asked not in have:
            raise SystemExit(f"LSH_DEVICE={asked!r}: expected one of {', '.join(have)}")
        if not have[asked]:
            raise SystemExit(f"LSH_DEVICE={asked}: this machine has no such device")
        return asked
    return "cuda" if cuda else "mps" if mps else "cpu"


NAME = choose(os.environ.get("LSH_DEVICE"), torch.cuda.is_available(), torch.backends.mps.is_available())
DEVICE = torch.device(NAME)
LABEL = LABELS[NAME]


def empty_cache():
    """Hand freed GPU memory back. Both allocators keep what a group leaves behind."""
    if NAME == "mps":
        torch.mps.empty_cache()
    elif NAME == "cuda":
        torch.cuda.empty_cache()


def synchronize():
    """Wait for the GPU to finish what it was given, so a timing means something."""
    if NAME == "mps":
        torch.mps.synchronize()
    elif NAME == "cuda":
        torch.cuda.synchronize()


def allocated_gb():
    """What the allocator holds, used or kept: what the system sees as taken."""
    if NAME == "mps":
        return torch.mps.driver_allocated_memory() / GB
    if NAME == "cuda":
        return torch.cuda.memory_reserved() / GB
    return 0.0


def cap(gb):
    """Make running past `gb` an error. On Apple's GPU the fraction is of the
    recommended maximum; on an NVIDIA card it is of the card and cannot pass 1."""
    if NAME == "mps":
        torch.mps.set_per_process_memory_fraction(gb * GB / torch.mps.recommended_max_memory())
    elif NAME == "cuda":
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, gb * GB / total))


def meminfo_swap_gb(text):
    """Swap in use from the text of /proc/meminfo (kB), 0 where it says nothing."""
    kb = {}
    for line in text.splitlines():
        name, _, rest = line.partition(":")
        if name in ("SwapTotal", "SwapFree") and rest.split():
            kb[name] = int(rest.split()[0])
    return max(0, kb.get("SwapTotal", 0) - kb.get("SwapFree", 0)) / 2**20


def swap_used_gb(platform=sys.platform):
    """Swap in use, system-wide. 0 where it cannot be read: the watchdog then
    never fires, which is the right answer for a machine with no swap."""
    try:
        if platform == "darwin":
            out = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
            return float(out.split("used =")[1].split("M")[0]) / 1024
        with open("/proc/meminfo") as f:
            return meminfo_swap_gb(f.read())
    except (OSError, IndexError, ValueError):
        return 0.0


def peak_rss_gb(platform=sys.platform):
    """ru_maxrss is bytes on macOS and kilobytes on Linux."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / GB if platform == "darwin" else rss / 2**20
