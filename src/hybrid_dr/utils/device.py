"""GPU device selection and diagnostics."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass

import torch


@dataclass
class DeviceInfo:
    device: torch.device
    device_name: str
    cuda_available: bool
    cuda_version: str | None
    gpu_detected_wmi: str | None
    nvidia_smi: str | None
    note: str


def _wmi_gpu_name() -> str | None:
    try:
        out = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "(Get-CimInstance Win32_VideoController | Where-Object {$_.Name -like '*NVIDIA*'} | Select-Object -First 1 -ExpandProperty Name)",
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        name = out.stdout.strip()
        return name or None
    except Exception:
        return None


def _nvidia_smi() -> str | None:
    candidates = [
        "nvidia-smi",
        r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe",
        r"C:\Windows\System32\nvidia-smi.exe",
    ]
    for exe in candidates:
        try:
            out = subprocess.run(
                [exe, "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            if out.returncode == 0 and out.stdout.strip():
                return out.stdout.strip()
        except Exception:
            continue
    return None


def get_device(prefer_cuda: bool = True) -> torch.device:
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def get_device_info() -> DeviceInfo:
    cuda_ok = torch.cuda.is_available()
    if cuda_ok:
        device = torch.device("cuda")
        name = torch.cuda.get_device_name(0)
        note = "Using CUDA device for training."
    else:
        device = torch.device("cpu")
        name = "cpu"
        wmi = _wmi_gpu_name()
        if wmi and "950" in wmi:
            note = (
                f"NVIDIA GPU detected ({wmi}) but PyTorch CUDA is unavailable. "
                "Install a Maxwell-compatible CUDA build (e.g. torch 2.3.1+cu118) "
                "or update NVIDIA drivers with nvidia-smi in PATH."
            )
        elif wmi:
            note = f"NVIDIA GPU detected ({wmi}) but PyTorch CUDA unavailable; using CPU."
        else:
            note = "No CUDA GPU available; using CPU."

    return DeviceInfo(
        device=device,
        device_name=name,
        cuda_available=cuda_ok,
        cuda_version=getattr(torch.version, "cuda", None),
        gpu_detected_wmi=_wmi_gpu_name(),
        nvidia_smi=_nvidia_smi(),
        note=note,
    )


def print_device_info() -> DeviceInfo:
    info = get_device_info()
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA available: {info.cuda_available}")
    if info.cuda_version:
        print(f"PyTorch CUDA build: {info.cuda_version}")
    print(f"Device: {info.device_name}")
    if info.gpu_detected_wmi:
        print(f"WMI GPU: {info.gpu_detected_wmi}")
    if info.nvidia_smi:
        print(f"nvidia-smi: {info.nvidia_smi}")
    print(f"Note: {info.note}")
    return info
