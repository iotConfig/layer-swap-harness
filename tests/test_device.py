"""Which GPU a run uses, and what is read differently on each. No model is loaded and no GPU is needed."""
import os
import sys

import pytest

torch = pytest.importorskip("torch")

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import device  # noqa: E402


@pytest.mark.parametrize("cuda, mps, name", [
    (True, False, "cuda"), (False, True, "mps"), (False, False, "cpu"),
    (True, True, "cuda"),   # cannot happen today; an NVIDIA card wins if it ever does
])
def test_the_best_device_the_machine_has_is_chosen(cuda, mps, name):
    assert device.choose(None, cuda, mps) == name
    assert device.choose("", cuda, mps) == name


def test_a_device_can_be_asked_for_by_name():
    assert device.choose("cpu", True, False) == "cpu"
    assert device.choose(" MPS ", False, True) == "mps"


def test_asking_for_a_device_the_machine_lacks_stops_the_run():
    with pytest.raises(SystemExit, match="no such device"):
        device.choose("cuda", False, True)
    with pytest.raises(SystemExit, match="expected one of"):
        device.choose("gpu", True, True)


def test_this_machine_gets_a_device_torch_can_use():
    assert device.NAME in device.LABELS and device.LABEL == device.LABELS[device.NAME]
    assert torch.zeros(1, device=device.DEVICE).device.type == device.NAME
    device.empty_cache()
    device.synchronize()
    assert device.allocated_gb() >= 0


def test_swap_in_use_is_read_from_meminfo():
    text = "MemTotal:       65806296 kB\nSwapCached:        1024 kB\nSwapTotal:       8388608 kB\nSwapFree:        6291456 kB\n"
    assert device.meminfo_swap_gb(text) == 2.0
    assert device.meminfo_swap_gb("MemTotal: 1 kB\n") == 0.0       # a container with no swap lines
    assert device.meminfo_swap_gb("SwapTotal: 0 kB\nSwapFree: 0 kB\n") == 0.0


def test_swap_and_peak_memory_are_numbers_on_this_machine():
    assert device.swap_used_gb() >= 0
    assert 0 < device.peak_rss_gb() < 1024


def test_peak_memory_is_kilobytes_on_linux_and_bytes_on_a_mac():
    assert device.peak_rss_gb("linux") == pytest.approx(device.peak_rss_gb("darwin") * 1024)
