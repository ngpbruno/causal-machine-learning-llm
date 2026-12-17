"""Check that PyTorch sees the NVIDIA GPU: uv run scripts/00_check_gpu.py"""

import torch


def main():
    print(f"PyTorch {torch.__version__}")
    print(f"Built for CUDA: {torch.version.cuda}")  # None means a CPU build
    if not torch.cuda.is_available():
        print("CUDA is NOT available: the scripts will run on the CPU.")
        return
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    free, total = torch.cuda.mem_get_info()
    print(f"Memory: {free / 1e9:.1f} GB free of {total / 1e9:.1f} GB")
    x = torch.randn(2048, 2048, device="cuda")
    print(f"Test multiplication on the GPU: OK ({(x @ x).sum().item():.1f})")


if __name__ == "__main__":
    main()
