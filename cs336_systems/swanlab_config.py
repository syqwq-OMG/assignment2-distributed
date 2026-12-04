"""SwanLab 配置脚本（基于 doc/assignment3.md 官方配置规范）。

提供分布式训练（DDP / FSDP）下的实验配置记录、正式训练 8 小时计时、
本地 JSONL 日志落盘以及 SwanLab 在线/离线指标上传功能。
"""

from __future__ import annotations

import argparse
import getpass
import json
import logging
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

try:
    import swanlab
except ImportError:
    swanlab = None


# ============================================================
# 实验基本配置
# ============================================================

TRAINING_BUDGET_SECONDS = 8 * 3600
REQUIRED_WORLD_SIZE = 2
REQUIRED_SEQLEN = 4096
REQUIRED_VALID_SEQS = 256

DEFAULT_LOGDIR = f"/mnt/mnt/zjdx/data/intermediate/{getpass.getuser()}/swanlog"

_start_time: float | None = None
_elapsed_offset: float = 0.0
_log_file: Path | None = None
_log_step: int = 0


def get_local_log_file() -> Path | None:
    """返回当前实验的本地 JSONL 日志文件路径。"""
    return _log_file


# ============================================================
# DDP 相关辅助函数
# ============================================================


def _is_main_process() -> bool:
    """判断当前进程是否为 Rank 0。"""
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank() == 0
    return int(os.environ.get("RANK", "0")) == 0


def _get_world_size() -> int:
    """获取当前分布式训练的进程数量。"""
    if dist.is_available() and dist.is_initialized():
        return dist.get_world_size()
    return int(os.environ.get("WORLD_SIZE", "1"))


# ============================================================
# 实验配置提取
# ============================================================


def _extract_config_from_args(args) -> dict[str, Any]:
    """从 args 对象中自动提取实验超参数。"""
    config: dict[str, Any] = {}

    # 模型参数
    model_params = [
        "vocab_size",
        "context_length",
        "seqlen",
        "d_model",
        "num_layers",
        "num_heads",
        "d_ff",
        "model_size",
    ]

    # 训练参数
    training_params = [
        "batch_size",
        "micro_batch_size",
        "gradient_accumulation_steps",
        "grad_accum_steps",
        "learning_rate",
        "min_learning_rate",
        "lr_schedule",
        "max_iters",
        "max_time_hours",
        "warmup_iters",
        "weight_decay",
        "grad_clip",
        "optimizer",
        "parallel_mode",
        "attn_backend",
        "activation_checkpointing",
        "seed",
    ]

    # 设备及计算精度
    device_params = [
        "device",
        "dtype",
        "world_size",
    ]

    # 验证配置
    validation_params = [
        "eval_interval",
        "num_eval_batches",
        "valid_seqs",
    ]

    # 分词器配置
    tokenizer_params = [
        "tokenizer",
        "tokenizer_path",
        "special_tokens",
    ]

    all_params = model_params + training_params + device_params + validation_params + tokenizer_params

    for param in all_params:
        if hasattr(args, param):
            config[param] = _to_json_value(getattr(args, param))

    return config


def _to_json_value(value: Any) -> Any:
    """将常用 Python 对象和 Tensor 转换为可序列化数据。"""
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu()
        if value.numel() == 1:
            return value.item()
        return value.tolist()

    if isinstance(value, Path):
        return str(value)

    if isinstance(value, torch.dtype):
        return str(value)

    if isinstance(value, torch.device):
        return str(value)

    if isinstance(value, (list, tuple)):
        return [_to_json_value(v) for v in value]

    if isinstance(value, dict):
        return {str(k): _to_json_value(v) for k, v in value.items()}

    if isinstance(value, (str, int, float, bool, type(None))):
        return value

    if hasattr(value, "item"):
        try:
            return value.item()
        except (ValueError, TypeError):
            pass

    return str(value)


# ============================================================
# 本地日志记录
# ============================================================


def _write_local_log(data: dict[str, Any]) -> None:
    """将实验指标保存为本地 JSONL 日志。"""
    if not _is_main_process():
        return

    if _log_file is None:
        raise RuntimeError("请先调用 init_swanlab()")

    record = {key: _to_json_value(value) for key, value in data.items()}

    with open(_log_file, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()


# ============================================================
# SwanLab 初始化
# ============================================================


def init_swanlab(
    args=None,
    model=None,
    project: str | None = None,
    workspace: str | None = None,
    run_name: str | None = None,
    config: dict[str, Any] | None = None,
    log_config: bool = True,
    mode: str | None = None,
    logdir: str | None = None,
) -> Any | None:
    """
    初始化 SwanLab。

    仅 Rank 0 执行初始化。
    SwanLab 初始化阶段不开始正式训练计时。
    """
    global _log_file
    global _log_step
    global _start_time
    global _elapsed_offset

    if not _is_main_process():
        return None

    _log_step = 0
    _start_time = None
    _elapsed_offset = 0.0

    if not log_config:
        config = {}
    elif config is None and args is not None:
        config = _extract_config_from_args(args)
    elif config is None:
        config = {}

    config = dict(config)
    use_swanlab = True

    # 从命令行参数中读取实验配置
    if args is not None:
        use_swanlab = bool(getattr(args, "use_swanlab", True))
        project = project or getattr(args, "swanlab_project", None)
        workspace = workspace or getattr(args, "swanlab_workspace", None)
        run_name = run_name or getattr(args, "swanlab_run_name", None)
        mode = mode or getattr(args, "swanlab_mode", None)
        logdir = logdir or getattr(args, "swanlab_logdir", None)

    project = project or "Assignment3-DDP"
    run_name = run_name or f"ddp-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    mode = mode or os.environ.get("SWANLAB_MODE", "online")

    if mode not in ("online", "offline"):
        raise ValueError("正式实验仅支持 online 和 offline 模式")

    explicit_logdir = logdir or os.environ.get("SWANLAB_LOGDIR")
    if explicit_logdir:
        resolved_logdir = Path(explicit_logdir).resolve()
        resolved_logdir.mkdir(parents=True, exist_ok=True)
    else:
        resolved_logdir = Path(DEFAULT_LOGDIR).resolve()
        try:
            resolved_logdir.mkdir(parents=True, exist_ok=True)
        except OSError:
            fallback_base = getattr(args, "output_dir", "runs/owt_distributed") if args is not None else "runs"
            resolved_logdir = (Path(fallback_base) / "swanlog").resolve()
            resolved_logdir.mkdir(parents=True, exist_ok=True)
            logging.warning(
                "默认 SwanLab 日志目录 %s 不可写，已回退至 %s",
                DEFAULT_LOGDIR,
                resolved_logdir,
            )

    # 每次实验使用独立的本地训练日志
    _log_file = resolved_logdir / f"training-{time.time_ns()}.jsonl"

    # 记录实验要求及实际环境
    config.update(
        {
            "world_size": _get_world_size(),
            "required_world_size": REQUIRED_WORLD_SIZE,
            "required_seqlen": REQUIRED_SEQLEN,
            "required_valid_seqs": REQUIRED_VALID_SEQS,
            "training_budget_hours": 8,
            "pytorch_version": str(torch.__version__),
            "cuda_version": torch.version.cuda,
            "swanlab_version": getattr(swanlab, "__version__", None),
            "swanlab_mode_requested": mode,
        }
    )

    if model is not None:
        unsharded_n = getattr(model, "_unsharded_num_parameters", None)
        config["num_parameters"] = (
            int(unsharded_n) if unsharded_n is not None else sum(p.numel() for p in model.parameters())
        )

    config = _to_json_value(config)

    swanlab_run = None
    if not use_swanlab:
        logging.info("SwanLab 未启用（--no-use_swanlab），仅保存本地 JSONL 日志")
    elif swanlab is None:
        logging.error("未安装 swanlab 库，将仅保存本地 JSONL 日志")
    else:
        try:
            # Guard against SwanLab 0.10.6 Pydantic _QuoteAwareEnvSettingsSource choking on SWANLAB_PROJECT
            os.environ.pop("SWANLAB_PROJECT", None)
            # 创建 SwanLab 实验
            swanlab_run = swanlab.init(
                project=project,
                workspace=workspace,
                experiment_name=run_name,
                config=config,
                logdir=str(resolved_logdir),
                mode=mode,
                on_online_error="offline",
            )

            # Loss vs Iteration
            swanlab.define_metric("train/loss", x_axis="train/iteration")
            swanlab.define_metric("val/loss", x_axis="val/iteration")
            swanlab.define_metric("train/lr", x_axis="train/iteration")
            swanlab.define_metric("train/grad_norm", x_axis="train/iteration")

            # Loss vs Time
            swanlab.define_metric("train/loss_vs_time", x_axis="time/elapsed_hours")
            swanlab.define_metric("val/loss_vs_time", x_axis="time/elapsed_hours")

            logging.info("SwanLab 初始化成功")
        except Exception as e:
            logging.error("SwanLab 初始化失败，将继续使用本地 JSONL 日志记录: %s", e)
            swanlab_run = None

    # 记录实验初始化信息
    _write_local_log(
        {
            "event": "initialization",
            "wall_time": datetime.now().isoformat(timespec="milliseconds"),
            "project": project,
            "run_name": run_name,
            "config": config,
        }
    )

    logging.info("Project: %s", project)
    logging.info("Run name: %s", run_name)
    logging.info("Local log file: %s", _log_file)

    return swanlab_run


# ============================================================
# 正式训练计时
# ============================================================


def start_training_timer(elapsed_offset: float = 0.0) -> None:
    """
    正式训练开始前调用。

    elapsed_offset:
        断点续训时传入之前已经使用的累计训练时间，
        单位为秒。续训不能重新计算 8 小时预算。
    """
    global _start_time
    global _elapsed_offset

    if elapsed_offset < 0:
        raise ValueError("elapsed_offset 不能为负数")

    _elapsed_offset = float(elapsed_offset)
    _start_time = time.perf_counter()

    if _is_main_process():
        _write_local_log(
            {
                "event": "training_start",
                "wall_time": datetime.now().isoformat(timespec="milliseconds"),
                "elapsed_offset": _elapsed_offset,
            }
        )
        logging.info("正式训练开始，累计已用时间 %.2f 秒", _elapsed_offset)


def get_elapsed_time() -> float:
    """获取累计正式训练时间，单位为秒。"""
    if _start_time is None:
        raise RuntimeError("请在正式训练前调用 start_training_timer()")
    return _elapsed_offset + time.perf_counter() - _start_time


def get_remaining_time() -> float:
    """获取剩余训练时间，单位为秒。"""
    return max(0.0, TRAINING_BUDGET_SECONDS - get_elapsed_time())


def training_budget_exceeded() -> bool:
    """判断是否已经达到 8 小时训练预算。"""
    return get_elapsed_time() >= TRAINING_BUDGET_SECONDS


# ============================================================
# SwanLab 指标上传
# ============================================================


def _log_to_swanlab(swanlab_run: Any, log_data: dict[str, Any]) -> None:
    """上传指标，使用独立且单调递增的日志 Step。"""
    global _log_step

    if swanlab_run is None or swanlab is None:
        return

    try:
        swanlab.log(log_data, step=_log_step)
    except Exception as e:
        logging.error("SwanLab 指标记录失败，指标已保存至本地 JSONL 日志: %s", e)
    finally:
        _log_step += 1


# ============================================================
# 训练指标记录
# ============================================================


def log_training_metrics(
    swanlab_run: Any,
    iteration: int,
    loss: float,
    learning_rate: float,
    grad_norm: float,
    **kwargs: Any,
) -> None:
    """
    记录训练指标。

    iteration:
        当前训练迭代次数。
    loss:
        双卡汇总后的全局 Train Loss。
    learning_rate:
        当前学习率。
    grad_norm:
        当前梯度范数。
    kwargs:
        可额外记录吞吐量、显存占用等指标。
    """
    if not _is_main_process():
        return

    elapsed_time = get_elapsed_time()

    log_data: dict[str, Any] = {
        "train/iteration": int(iteration),
        "train/loss": float(loss),
        "train/lr": float(learning_rate),
        "train/grad_norm": float(grad_norm),
        "time/elapsed_seconds": elapsed_time,
        "time/elapsed_hours": elapsed_time / 3600,
        "train/loss_vs_time": float(loss),
        "train/within_budget": int(elapsed_time <= TRAINING_BUDGET_SECONDS),
    }

    # 额外指标不能覆盖核心实验指标
    extra_metrics = {key: _to_json_value(value) for key, value in kwargs.items()}
    extra_metrics.update(log_data)
    log_data = extra_metrics

    # 优先保存本地日志
    _write_local_log(
        {
            **log_data,
            "event": "train",
            "wall_time": datetime.now().isoformat(timespec="milliseconds"),
        }
    )

    # 上传 SwanLab
    _log_to_swanlab(swanlab_run, log_data)

    logging.info(
        "Train | iteration=%d | elapsed=%.2fs | loss=%.6f | grad_norm=%.6f | lr=%.8g",
        iteration,
        elapsed_time,
        float(loss),
        float(grad_norm),
        float(learning_rate),
    )


# ============================================================
# 验证指标记录
# ============================================================


def log_validation_metrics(
    swanlab_run: Any,
    iteration: int,
    val_loss: float,
    val_shape,
    valid_seqs: int,
    valid_tokens: int,
    **kwargs: Any,
) -> None:
    """
    记录完整验证过程的指标。

    iteration:
        当前验证对应的训练迭代次数。
    val_loss:
        双卡汇总后的全局 Validation Loss。
    val_shape:
        完整验证数据的逻辑 Shape，正常情况下应为 (256, 4096)。
    valid_seqs:
        本次完整验证实际处理的序列总数。
    valid_tokens:
        本次完整验证实际参与 Loss 计算的 Token 数量。
    """
    if not _is_main_process():
        return

    elapsed_time = get_elapsed_time()
    val_shape = tuple(int(v) for v in val_shape)

    if len(val_shape) != 2:
        raise ValueError("val_shape 应为二维 Shape，例如 (256, 4096)")

    # 检查验证数据是否满足实验要求
    valid_config_ok = (
        val_shape == (REQUIRED_VALID_SEQS, REQUIRED_SEQLEN)
        and int(valid_seqs) == REQUIRED_VALID_SEQS
        and 0 < int(valid_tokens) <= REQUIRED_VALID_SEQS * REQUIRED_SEQLEN
    )

    if not valid_config_ok:
        logging.warning(
            "验证数据配置不符合实验要求：shape=%s, valid_seqs=%s, valid_tokens=%s",
            val_shape,
            valid_seqs,
            valid_tokens,
        )

    log_data: dict[str, Any] = {
        "val/iteration": int(iteration),
        "val/loss": float(val_loss),
        "val/shape_0": int(val_shape[0]),
        "val/shape_1": int(val_shape[1]),
        "val/num_sequences": int(valid_seqs),
        "val/num_tokens": int(valid_tokens),
        "val/config_valid": int(valid_config_ok),
        "time/elapsed_seconds": elapsed_time,
        "time/elapsed_hours": elapsed_time / 3600,
        "val/loss_vs_time": float(val_loss),
        "val/within_budget": int(elapsed_time <= TRAINING_BUDGET_SECONDS),
    }

    extra_metrics = {key: _to_json_value(value) for key, value in kwargs.items()}
    extra_metrics.update(log_data)
    log_data = extra_metrics

    # 保存本地验证日志
    _write_local_log(
        {
            **log_data,
            "event": "validation",
            "wall_time": datetime.now().isoformat(timespec="milliseconds"),
            "validation_shape": list(val_shape),
        }
    )

    # 上传 SwanLab
    _log_to_swanlab(swanlab_run, log_data)

    logging.info(
        "Validation | iteration=%d | elapsed=%.2fs | loss=%.6f | shape=%s | sequences=%d | tokens=%d",
        iteration,
        elapsed_time,
        float(val_loss),
        str(val_shape),
        valid_seqs,
        valid_tokens,
    )


# ============================================================
# 结束 SwanLab 实验
# ============================================================


def finish_swanlab(swanlab_run: Any) -> None:
    """训练结束后保存最终时间并结束 SwanLab 实验。"""
    if not _is_main_process():
        return

    if _start_time is not None:
        elapsed_time = get_elapsed_time()
        _write_local_log(
            {
                "event": "training_finish",
                "wall_time": datetime.now().isoformat(timespec="milliseconds"),
                "elapsed_seconds": elapsed_time,
                "elapsed_hours": elapsed_time / 3600,
            }
        )
        logging.info("累计训练时间: %.6f 小时", elapsed_time / 3600)

    if swanlab_run is not None and swanlab is not None:
        try:
            swanlab.finish()
        except Exception as e:
            logging.error("SwanLab 结束记录失败: %s", e)

    logging.info("SwanLab 实验记录结束")
    logging.info("本地训练日志: %s", _log_file)


# ============================================================
# 命令行参数
# ============================================================


def add_swanlab_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """向训练脚本的 ArgumentParser 添加 SwanLab 与验证相关参数。"""
    parser.add_argument(
        "--use_swanlab",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="启用 SwanLab 实验记录（默认开启，可通过 --no-use_swanlab 关闭在线/离线上传）",
    )
    parser.add_argument(
        "--swanlab_project",
        type=str,
        default="Assignment3-DDP",
        help="SwanLab 项目名称",
    )
    parser.add_argument(
        "--swanlab_workspace",
        type=str,
        default=None,
        help="SwanLab 工作空间",
    )
    parser.add_argument(
        "--swanlab_run_name",
        type=str,
        default=None,
        help="SwanLab 实验名称",
    )
    parser.add_argument(
        "--swanlab_mode",
        type=str,
        choices=["online", "offline"],
        default=None,
        help="SwanLab 实验记录模式",
    )
    parser.add_argument(
        "--swanlab_logdir",
        type=str,
        default=None,
        help="SwanLab 本地日志目录",
    )
    parser.add_argument(
        "--eval_interval",
        type=int,
        default=500,
        help="每隔多少训练迭代执行一次验证",
    )
    parser.add_argument(
        "--valid_seqs",
        "--num_valid_seqs",
        dest="valid_seqs",
        type=int,
        default=256,
        help="每次完整验证的全局序列总数（256 x 4096 ~= 1M tokens）",
    )
    return parser


if __name__ == "__main__":
    print("这是 SwanLab 配置模块，请在 DDP 训练脚本中导入使用。")
