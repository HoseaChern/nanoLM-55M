"""环境自检: 确认 CUDA 版 PyTorch 与 bf16 可用.

为什么必须先做这一步 (计划书 11.2 节 M0.1):
    1. 若 uv 解析到 CPU wheel, 训练会在第一个 CUDA kernel 处失败, 而显存占用
       始终为 0, 该现象容易被误判为模型或 batch 配置问题;
    2. bf16 是 4.4 节混合精度的前提. 若设备不支持 bf16, 必须改用 fp16 加
       GradScaler, 检查点状态要多保存一项 (5.1 节第 4 项), 训练脚本也随之改变.

本脚本不训练、不分配大块显存, 只读取设备属性.
"""

from __future__ import annotations

import sys

import torch


def main() -> int:
    checks: list[tuple[str, bool, str]] = []

    # 1. CUDA 可用性. 这是"能否在本机训练"的总开关.
    cuda_available = torch.cuda.is_available()
    checks.append(("torch.cuda.is_available()", cuda_available, ""))

    if not cuda_available:
        print("PyTorch 版本:", torch.__version__)
        print("CUDA 版本:", torch.version.cuda)
        for name, ok, _ in checks:
            print(f"  [{'OK' if ok else 'FAIL'}] {name}")
        print("\n原因: 未检测到 CUDA 设备, 检查驱动与 uv 安装的 torch wheel.")
        return 1

    # 2. wheel 是否为 CUDA 版本. 纯 CPU wheel 的 torch.version.cuda 为 None.
    cuda_version = torch.version.cuda
    is_cuda_build = cuda_version is not None
    checks.append(("CUDA 版本号非空", is_cuda_build, str(cuda_version)))

    # 3. 设备属性. 计算能力 >= 8.0 (Ampere 及以后) 才支持 bf16 张量核.
    props = torch.cuda.get_device_properties(0)
    capability = f"{props.major}.{props.minor}"
    checks.append(("计算能力 >= 8.0", props.major >= 8, capability))

    # 4. bf16 支持. 这是 4.4 节决定的直接依据.
    bf16_supported = torch.cuda.is_bf16_supported()
    checks.append(("bf16 可用", bf16_supported, ""))

    # 5. 显存可见量. 8 GB 卡在桌面占用下通常可见 7.5-7.9 GiB.
    free_bytes, total_bytes = torch.cuda.mem_get_info(0)
    total_gib = total_bytes / 1024**3
    free_gib = free_bytes / 1024**3
    checks.append(("可见显存 >= 7 GiB", total_gib >= 7.0, f"{free_gib:.2f} / {total_gib:.2f} GiB"))

    print("设备信息:")
    print(f"  GPU                 {props.name}")
    print(f"  torch               {torch.__version__}")
    print(f"  CUDA runtime        {cuda_version}")
    print(f"  计算能力            {capability}")
    print(f"  显存(空闲/总量)     {free_gib:.2f} / {total_gib:.2f} GiB")
    print("\n检查项:")
    for name, ok, detail in checks:
        suffix = f"  ({detail})" if detail else ""
        print(f"  [{'OK' if ok else 'FAIL'}] {name}{suffix}")

    failed = [name for name, ok, _ in checks if not ok]
    if failed:
        print(f"\n未通过: {failed}")
        return 1

    print("\n结论: 环境满足 bf16 训练条件.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
