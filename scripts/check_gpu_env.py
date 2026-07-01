"""Check PyTorch, CUDA, GPU, and Ultralytics readiness for YOLO training."""

from __future__ import annotations

import platform
import os
import shutil
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    print(f"Python: {sys.version.split()[0]} ({platform.platform()})")

    try:
        import torch
    except ImportError:
        print("PyTorch: not installed")
        print("Action: install a CUDA-compatible PyTorch build, then reinstall requirements.txt.")
        return

    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"CUDA version from PyTorch: {torch.version.cuda}")
    cudnn_version = torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None
    print(f"cuDNN version: {cudnn_version}")

    nvidia_smi = shutil.which("nvidia-smi")
    print(f"nvidia-smi available: {bool(nvidia_smi)}")
    if nvidia_smi:
        try:
            result = subprocess.run(
                [nvidia_smi, "--query-gpu=name,memory.total", "--format=csv,noheader"],
                check=False,
                capture_output=True,
                text=True,
                timeout=10,
            )
            if result.stdout.strip():
                print("nvidia-smi GPUs:")
                for line in result.stdout.strip().splitlines():
                    print(f"  {line}")
        except Exception as exc:
            print(f"nvidia-smi query failed: {exc}")

    yolo_config_root = PROJECT_ROOT / "outputs" / ".ultralytics"
    yolo_config_root.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(yolo_config_root))
    try:
        import ultralytics

        print(f"Ultralytics: {getattr(ultralytics, '__version__', 'unknown')}")
    except ImportError:
        print("Ultralytics: not installed")
    except Exception as exc:
        print(f"Ultralytics: import failed ({exc})")
        print(f"Action: ensure YOLO_CONFIG_DIR is writable. Current: {os.environ.get('YOLO_CONFIG_DIR')}")

    if not torch.cuda.is_available():
        print("\nCUDA is not available.")
        print("Action items:")
        print("  - Check NVIDIA driver installation.")
        print("  - Run nvidia-smi in a terminal.")
        print("  - Install a CUDA-compatible PyTorch build.")
        print("Multi-GPU ready: False")
        return

    gpu_count = torch.cuda.device_count()
    print(f"Number of GPUs: {gpu_count}")
    tensor_ok = True
    for index in range(gpu_count):
        props = torch.cuda.get_device_properties(index)
        total_gb = props.total_memory / (1024**3)
        allocated_gb = torch.cuda.memory_allocated(index) / (1024**3)
        reserved_gb = torch.cuda.memory_reserved(index) / (1024**3)
        print(f"GPU {index}: {props.name}")
        print(f"  total VRAM: {total_gb:.2f} GB")
        print(f"  allocated: {allocated_gb:.3f} GB")
        print(f"  reserved: {reserved_gb:.3f} GB")
        try:
            device = torch.device(f"cuda:{index}")
            x = torch.ones((16, 16), device=device)
            y = (x @ x).sum().item()
            print(f"  tensor test: ok ({y:.1f})")
        except Exception as exc:
            tensor_ok = False
            print(f"  tensor test: failed ({exc})")

    print(f"Multi-GPU ready: {gpu_count >= 2 and tensor_ok}")


if __name__ == "__main__":
    main()
