"""第 0 关真实环境验收脚本（三层配置 + RTX 5060 Ti CUDA + 首轮 MiniMax 对话）。

运行方式（使用本机 MyPytorch 环境）：
    D:\\anaconda3\\envs\\MyPytorch\\python.exe scripts\\check_stage0.py

可选参数：
    --skip-llm        仅检查三层配置与本地 CUDA/工具链，不消耗 Token 发起对话
    --model <NAME>    临时指定对话模型名称（等价于终端覆盖 LLM_MODEL）
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

# 确保直接运行 `python scripts/check_stage0.py` 时能够正确导入项目根目录下的 dynopt 包
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dynopt.config import load_settings
from dynopt.llm import run_minimal_smoke_chat


def check_config_layer() -> tuple[bool, object]:
    """第 1 项验收：检查三层配置加载、密钥继承与脱敏摘要。"""
    print("=" * 68)
    print("[1/3] 检查三层配置中心（环境变量 > 项目 .env > 共享 .env）")
    print("=" * 68)
    settings = load_settings(project_root=PROJECT_ROOT)
    summary = settings.safe_summary()
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    has_llm_key = bool(settings.resolved_llm_api_key)
    has_embed_key = bool(settings.resolved_embedding_api_key)
    print(f"\n- 主对话模型密钥已就绪: {has_llm_key}")
    print(f"- RAG 向量/重排密钥已就绪: {has_embed_key}")
    return has_llm_key, settings


def check_cuda_and_toolchains(settings) -> bool:
    """第 2 项验收：检查本机 CUDA GPU 算力以及 TeX Live / dl_framework 路径。"""
    print("\n" + "=" * 68)
    print("[2/3] 检查本机 MyPytorch CUDA GPU 与科研工具链路径")
    print("=" * 68)
    print(f"- 当前运行解释器: {sys.executable}")
    print(f"- SCIENCE_PYTHON 存在: {settings.science_python.is_file()} ({settings.science_python})")
    print(f"- DL_FRAMEWORK_DIR 存在: {settings.dl_framework_dir.is_dir()} ({settings.dl_framework_dir})")
    pdflatex_exe = settings.texlive_bin_dir / "pdflatex.exe"
    print(f"- TeX Live pdflatex 存在: {pdflatex_exe.is_file()} ({pdflatex_exe})")

    import torch

    cuda_ok = torch.cuda.is_available()
    print(f"- PyTorch 版本: {torch.__version__}")
    print(f"- CUDA 可用: {cuda_ok}")
    if not cuda_ok:
        print("  [警告] 当前解释器未检测到可用 CUDA GPU！")
        return False

    gpu_name = torch.cuda.get_device_name(0)
    total_mem_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    # 在 GPU 上执行一次轻量矩阵乘法，确保不只是驱动可见，而是真正能算出结果
    a = torch.randn((128, 128), device="cuda")
    b = torch.randn((128, 128), device="cuda")
    c = a @ b
    torch.cuda.synchronize()
    print(f"- 检测到 GPU: {gpu_name} ({total_mem_gb:.1f} GB 显存)")
    print(f"- GPU 矩阵乘法冒烟校验通过: shape={tuple(c.shape)}, mean={c.mean().item():.4f}")
    return True


async def check_first_llm_turn(settings, model_override: str | None) -> bool:
    """第 3 项验收：使用 OpenAI Agents SDK 发起第一轮最小对话，确认无云端 Tracing 报错。"""
    target_model = model_override or settings.llm_model
    print("\n" + "=" * 68)
    print(f"[3/3] 发起第一轮最小对话（模型: {target_model}）")
    print("=" * 68)
    try:
        reply = await run_minimal_smoke_chat(settings=settings, model_name=model_override)
    except Exception as exc:
        print(f"[失败] 对话调用报错: {type(exc).__name__}: {exc}")
        print(
            "\n排查建议：\n"
            "  1. 若提示模型名不存在（例如账号暂未开放 MiniMax-M4），可在项目 .env 修改 "
            "LLM_MODEL=MiniMax-M3.1-Flash，或运行本脚本时附加 --model MiniMax-M3.1-Flash；\n"
            "  2. 检查共享文件 E:\\agentlearning\\.env 中的 MINIMAX_API_KEY / MINIMAX_BASE_URL 是否有效。"
        )
        return False

    print(f"- 模型回复: {reply}")
    if not reply:
        print("[失败] 模型返回了空字符串！")
        return False
    print("- 第一轮对话成功，且已关闭 OpenAI 云端 Tracing，无云端上报报错。")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="DynOpt-Master 第 0 关真实环境验收脚本")
    parser.add_argument("--skip-llm", action="store_true", help="跳过真实大模型对话测试")
    parser.add_argument("--model", type=str, default=None, help="临时覆盖主对话模型名称")
    args = parser.parse_args()

    config_ok, settings = check_config_layer()
    cuda_ok = check_cuda_and_toolchains(settings)

    llm_ok = True
    if not args.skip_llm:
        if not config_ok:
            print("\n[跳过] 未读取到有效 API Key，无法发起真实对话。")
            llm_ok = False
        else:
            llm_ok = asyncio.run(check_first_llm_turn(settings, args.model))

    print("\n" + "=" * 68)
    all_ok = config_ok and cuda_ok and llm_ok
    print(f"第 0 关真实环境验收结论: {'PASS (全部通过)' if all_ok else 'FAIL (请查看上方失败项)'}")
    print("=" * 68)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
