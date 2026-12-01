"""Verify the CUDA environment for Phase 8C QLoRA SFT training.

Checks package versions, CUDA availability and ``sm_120`` support, a real
bfloat16 GEMM, and a real bitsandbytes NF4 ``Linear4bit`` forward pass. Exits
non-zero if any check fails.
"""

import sys


def _versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    names = ("torch", "transformers", "trl", "peft", "bitsandbytes", "accelerate", "datasets")
    for name in names:
        module = __import__(name)
        versions[name] = str(getattr(module, "__version__", "unknown"))
    return versions


def _check_cuda() -> None:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("torch.cuda.is_available() is False")
    device = torch.cuda.current_device()
    name = torch.cuda.get_device_name(device)
    major, minor = torch.cuda.get_device_capability(device)
    sm_arch = f"sm_{major}{minor}"
    arch_list = torch.cuda.get_arch_list()
    if sm_arch not in arch_list:
        raise RuntimeError(f"{sm_arch} not in torch.cuda.get_arch_list(): {arch_list}")
    print(f"GPU: {name} (compute {major}.{minor}, {sm_arch}, cuda {torch.version.cuda})")


def _check_bf16_gemm() -> None:
    import torch

    a = torch.randn(512, 512, dtype=torch.bfloat16, device="cuda")
    b = torch.randn(512, 512, dtype=torch.bfloat16, device="cuda")
    c = a @ b
    torch.cuda.synchronize()
    if c.shape != (512, 512) or not torch.isfinite(c.float()).all():
        raise RuntimeError("bfloat16 GEMM produced unexpected results")


def _check_bnb_nf4() -> None:
    import bitsandbytes as bnb
    import torch

    linear = bnb.nn.Linear4bit(
        256, 256, bias=False, compute_dtype=torch.bfloat16, quant_type="nf4"
    ).cuda()
    x = torch.randn(8, 256, dtype=torch.bfloat16, device="cuda")
    out = linear(x)
    torch.cuda.synchronize()
    if out.shape != (8, 256) or not torch.isfinite(out.float()).all():
        raise RuntimeError("Linear4bit NF4 forward produced unexpected results")


def main(argv: list[str] | None = None) -> int:
    del argv
    try:
        for name, version in _versions().items():
            print(f"{name}: {version}")
        _check_cuda()
        _check_bf16_gemm()
        _check_bnb_nf4()
        print("All GPU environment checks passed.")
        return 0
    except Exception as exc:
        print(f"GPU environment check FAILED: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
