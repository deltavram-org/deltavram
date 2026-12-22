"""Runtime GPU capability and OS-transport probe (DLPack vs. 2-process CUDA IPC)."""

from __future__ import annotations

import platform
from dataclasses import dataclass
from typing import Literal

import torch
import torch.multiprocessing as mp


@dataclass(frozen=True)
class HardwareProfile:
    os_platform: str
    is_wsl2: bool
    cuda_available: bool
    device_name: str
    compute_capability: str
    sm_count: int
    vram_free_gb: float
    vram_total_gb: float
    torch_cuda_version: str
    cuda_ipc_supported: bool
    cuda_ipc_detail: str
    recommended_handoff: Literal["dlpack_in_process", "cuda_ipc_or_dlpack", "cpu_only"]


def _ipc_consumer_worker(in_q, out_q) -> None:
    """Runs in a spawned child process to empirically verify cudaIpcOpenMemHandle."""
    try:
        tensor = in_q.get(timeout=10)
        total = float(tensor.sum().item())
        del tensor
        out_q.put(("ok", total))
    except Exception as exc:
        out_q.put(("err", f"{type(exc).__name__}: {exc}"))


def probe_two_process_cuda_ipc(device: str | torch.device = "cuda:0") -> tuple[bool, str]:
    """Verify cross-process CUDA IPC by reading a shared CUDA tensor in a spawned process."""
    if not torch.cuda.is_available():
        return False, "CUDA unavailable"

    ctx = mp.get_context("spawn")
    in_q = ctx.Queue()
    out_q = ctx.Queue()
    proc = ctx.Process(target=_ipc_consumer_worker, args=(in_q, out_q))
    proc.start()
    try:
        t = torch.ones(256, device=device, dtype=torch.float32)
        in_q.put(t)
        status, payload = out_q.get(timeout=20)
        del t
        torch.cuda.synchronize(device)
        proc.join(timeout=10)
        if status == "ok" and abs(float(payload) - 256.0) < 1e-3:
            return True, "verified 2-process CUDA tensor read"
        return False, str(payload)
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"
    finally:
        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=5)


def probe_hardware(
    device: str | torch.device = "cuda:0",
    check_ipc: bool = True,
) -> HardwareProfile:
    """Inspect active CUDA device, free VRAM, WSL2 state, and IPC transport capability."""
    os_plat = platform.platform()
    is_wsl2 = "microsoft" in platform.release().lower()

    if not torch.cuda.is_available():
        return HardwareProfile(
            os_platform=os_plat,
            is_wsl2=is_wsl2,
            cuda_available=False,
            device_name="none",
            compute_capability="0.0",
            sm_count=0,
            vram_free_gb=0.0,
            vram_total_gb=0.0,
            torch_cuda_version=str(torch.version.cuda),
            cuda_ipc_supported=False,
            cuda_ipc_detail="CUDA unavailable",
            recommended_handoff="cpu_only",
        )

    dev = torch.device(device)
    props = torch.cuda.get_device_properties(dev)
    free_b, total_b = torch.cuda.mem_get_info(dev)

    if check_ipc:
        ipc_ok, ipc_detail = probe_two_process_cuda_ipc(dev)
    else:
        ipc_ok, ipc_detail = False, "skipped (check_ipc=False)"

    handoff: Literal["dlpack_in_process", "cuda_ipc_or_dlpack", "cpu_only"] = (
        "cuda_ipc_or_dlpack" if (ipc_ok and not is_wsl2) else "dlpack_in_process"
    )

    return HardwareProfile(
        os_platform=os_plat,
        is_wsl2=is_wsl2,
        cuda_available=True,
        device_name=props.name,
        compute_capability=f"{props.major}.{props.minor}",
        sm_count=props.multi_processor_count,
        vram_free_gb=round(free_b / 1e9, 3),
        vram_total_gb=round(total_b / 1e9, 3),
        torch_cuda_version=str(torch.version.cuda),
        cuda_ipc_supported=ipc_ok,
        cuda_ipc_detail=ipc_detail,
        recommended_handoff=handoff,
    )
