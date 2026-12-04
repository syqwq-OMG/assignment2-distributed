官方资料[Stanford CS336：Language Modeling from Scratch（Spring 2026）](https://cs336.stanford.edu/)/ [CS336 Assignment 2: Systems（2026 版 GitHub 仓库）](https://github.com/stanford-cs336/assignment2-systems)/ [OpenWebText 示例数据（Stanford CS336）](https://huggingface.co/datasets/stanford-cs336/owt-sample)

+ 小组作业
+ Assignment 分数：25
    - Data parallel training: 15
    - TP & PP backward implementation: 10

<img src="https://cdn.nlark.com/yuque/0/2025/png/52437949/1763430959002-b6c848de-13f2-4434-bbd6-2bdca0e8f96a.png" width="986" title="null" crop="0,0,1,1" id="UlXnX" class="ne-image">

模型规模预估方法：

+ MLP = 2 * d_model * d_ff * num_layers
+ Attention = 4 * d_model * d_model * num_layers
+ Embedding = 2 * #vocab * d_model

xl = (2 * 1.6 * 6.4 * 48 + 4 * 1.6 * 1.6 * 48 + 2 * 10 * 1.6) / 1024 ~= 1.47B

2.7B = (2 * 2.5 * 10 * 32 + 4 * 2.5 * 2.5 * 32 + 2 * 10 * 2.5) / 1024 ~= 2.4B (is there a problem?)

# 环境与数据
1. 共享环境

```bash
source /env/a3/bin/activate
```

2. DDP实验数据

```bash
#系统盘（推荐）
ls /data/owt/*.txt

#备份
ls -lh /mnt/mnt/zjdx/data/owt/*.txt
```

3. TP&PP实验数据

```bash
#系统盘（推荐）
ls /data/3-parallel-data/

#备份
ls -lh /mnt/mnt/zjdx/data/3-parallel-data/
```

/mnt/mnt/zjdx/data文件夹除了两个实验数据文件夹<font style="color:#DF2A3F;">大家为可读权限，其余均可写入，</font>方便大家存储中间数据，辛苦大家做好系统盘空间管理

# Distributed Data Parallel Training
xl/2.7B 模型，<font style="color:#DF2A3F;">在 2 × NVIDIA A100-SXM4-80GB GPU 上完成所有计算。每个实验任务仅允许使用分配的两张 GPU，不得占用其他学生的 GPU 资源</font>，OpenWebText 数据集训练 8 小时，实现最小的 valid loss，可以参考以下优化技巧： 

+ <font style="color:#000000;">Reducing the Number of Communication Calls with Bucketed Parameter Gradients</font>
+ <font style="color:#000000;">Overlapping Computation with Communication of Parameter Gradients</font>
+ <font style="color:#000000;">OS sharding</font>

<font style="color:#000000;">最终提供一个 Wandb 链接，展示训练过程中的 train/valid loss，最终取最后 8 个 valid loss 的平均作为模型训练效果</font>

+ <font style="color:#000000;">seqlen = 4096</font>
+ <font style="color:#000000;">#valid_seqs = 256, e.g., average loss over 1M tokens (ignoring masks)  </font>
+ <font style="color:#df2a3f;">需要同步提供一个日志文件，包含详细的训练过程，至少包括每一个 logging point 的背景时间、loss、grad_norm，以及 validation 数据的 shape 和 loss）</font>

**<font style="color:#000000;">owt数据：</font>**

```plain
wget https://huggingface.co/datasets/stanford-cs336/owt-sample/resolve/main/owt_train.txt.gz
gunzip owt_train.txt.gz
wget https://huggingface.co/datasets/stanford-cs336/owt-sample/resolve/main/owt_valid.txt.gz
gunzip owt_valid.txt.gz
```

**<u><font style="color:#000000;"></font></u>**

**<u><font style="color:#000000;"></font></u>**

**<u><font style="color:#000000;">SwanLab config：</font></u>**

由于当前开发机访问 W&B API 存在异常，可考虑仍然**<font style="color:#DF2A3F;">使用W&B offline模式</font>**或者选择**<font style="color:#DF2A3F;"> SwanLab </font>**记录训练过程。

公共环境已安装 SwanLab 0.10.6，并完成在线登录及数据上传测试，大家无需自行安装。

使用方法：

```bash
source /env/a3/bin/activate
swanlab login
```

API Key 可在以下页面获取：  
[https://swanlab.cn/space/~/settings#development](https://swanlab.cn/space/~/settings#development)

```python
"""
SwanLab 配置脚本：
- 本模块仅提供日志记录和计时功能，训练逻辑需自行实现。
"""

import os
import json
import time
import logging
import getpass

from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any

import torch
import torch.distributed as dist
import swanlab


# ============================================================
# 实验基本配置
# ============================================================

TRAINING_BUDGET_SECONDS = 8 * 3600
REQUIRED_WORLD_SIZE = 2
REQUIRED_SEQLEN = 4096
REQUIRED_VALID_SEQS = 256

DEFAULT_LOGDIR = (
    f"/mnt/mnt/zjdx/data/intermediate/"
    f"{getpass.getuser()}/swanlog"
)

_start_time = None
_elapsed_offset = 0.0
_log_file = None
_log_step = 0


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

def _extract_config_from_args(args) -> Dict:
    """从 args 对象中自动提取实验超参数。"""

    config = {}

    # 模型参数
    model_params = [
        "vocab_size",
        "context_length",
        "seqlen",
        "d_model",
        "num_layers",
        "num_heads",
        "d_ff"
    ]

    # 训练参数
    training_params = [
        "batch_size",
        "micro_batch_size",
        "gradient_accumulation_steps",
        "learning_rate",
        "max_iters",
        "warmup_iters",
        "weight_decay",
        "grad_clip",
        "optimizer",
        "seed"
    ]

    # 设备及计算精度
    device_params = [
        "device",
        "dtype",
        "world_size"
    ]

    # 验证配置
    validation_params = [
        "eval_interval",
        "num_eval_batches",
        "valid_seqs"
    ]

    # 分词器配置
    tokenizer_params = [
        "tokenizer",
        "tokenizer_path",
        "special_tokens"
    ]

    all_params = (
        model_params
        + training_params
        + device_params
        + validation_params
        + tokenizer_params
    )

    for param in all_params:
        if hasattr(args, param):
            config[param] = _to_json_value(
                getattr(args, param)
            )

    return config


def _to_json_value(value):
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
        return {
            str(k): _to_json_value(v)
            for k, v in value.items()
        }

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

def _write_local_log(data: Dict):
    """将实验指标保存为本地 JSONL 日志。"""

    if not _is_main_process():
        return

    if _log_file is None:
        raise RuntimeError("请先调用 init_swanlab()")

    record = {
        key: _to_json_value(value)
        for key, value in data.items()
    }

    with open(_log_file, "a", encoding="utf-8") as f:

        f.write(
            json.dumps(
                record,
                ensure_ascii=False
            ) + "\n"
        )

        f.flush()


# ============================================================
# SwanLab 初始化
# ============================================================

def init_swanlab(
    args=None,
    model=None,
    project: str = None,
    workspace: str = None,
    run_name: str = None,
    config: Dict = None,
    log_config: bool = True,
    mode: str = None,
    logdir: str = None
) -> Optional[Any]:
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

    # 从命令行参数中读取实验配置
    if args is not None:

        project = project or getattr(
            args, "swanlab_project", None
        )

        workspace = workspace or getattr(
            args, "swanlab_workspace", None
        )

        run_name = run_name or getattr(
            args, "swanlab_run_name", None
        )

        mode = mode or getattr(
            args, "swanlab_mode", None
        )

        logdir = logdir or getattr(
            args, "swanlab_logdir", None
        )

    project = project or "Assignment3-DDP"

    run_name = run_name or (
        f"ddp-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    )

    mode = mode or os.environ.get(
        "SWANLAB_MODE", "online"
    )

    if mode not in ("online", "offline"):
        raise ValueError(
            "正式实验仅支持 online 和 offline 模式"
        )

    logdir = logdir or os.environ.get(
        "SWANLAB_LOGDIR", DEFAULT_LOGDIR
    )

    logdir = Path(logdir).resolve()

    logdir.mkdir(parents=True, exist_ok=True)

    # 每次实验使用独立的本地训练日志
    _log_file = logdir / f"training-{time.time_ns()}.jsonl"

    # 记录实验要求及实际环境
    config.update({
        "world_size": _get_world_size(),
        "required_world_size": REQUIRED_WORLD_SIZE,
        "required_seqlen": REQUIRED_SEQLEN,
        "required_valid_seqs": REQUIRED_VALID_SEQS,
        "training_budget_hours": 8,
        "pytorch_version": str(torch.__version__),
        "cuda_version": torch.version.cuda,
        "swanlab_version": swanlab.__version__,
        "swanlab_mode_requested": mode
    })

    if model is not None:
        config["num_parameters"] = sum(
            p.numel() for p in model.parameters()
        )

    config = _to_json_value(config)

    # 创建 SwanLab 实验
    swanlab_run = swanlab.init(
        project=project,
        workspace=workspace,
        experiment_name=run_name,
        config=config,
        logdir=str(logdir),
        mode=mode,
        on_online_error="offline"
    )

    # Loss vs Iteration
    swanlab.define_metric(
        "train/loss",
        x_axis="train/iteration"
    )

    swanlab.define_metric(
        "val/loss",
        x_axis="val/iteration"
    )

    swanlab.define_metric(
        "train/lr",
        x_axis="train/iteration"
    )

    swanlab.define_metric(
        "train/grad_norm",
        x_axis="train/iteration"
    )

    # Loss vs Time
    swanlab.define_metric(
        "train/loss_vs_time",
        x_axis="time/elapsed_hours"
    )

    swanlab.define_metric(
        "val/loss_vs_time",
        x_axis="time/elapsed_hours"
    )

    # 记录实验初始化信息
    _write_local_log({
        "event": "initialization",
        "wall_time": datetime.now().isoformat(
            timespec="milliseconds"
        ),
        "project": project,
        "run_name": run_name,
        "config": config
    })

    logging.info("SwanLab 初始化成功")
    logging.info("Project: %s", project)
    logging.info("Run name: %s", run_name)
    logging.info("Local log file: %s", _log_file)

    return swanlab_run


# ============================================================
# 正式训练计时
# ============================================================

def start_training_timer(elapsed_offset: float = 0.0):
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

        _write_local_log({
            "event": "training_start",
            "wall_time": datetime.now().isoformat(
                timespec="milliseconds"
            ),
            "elapsed_offset": _elapsed_offset
        })

        logging.info(
            "正式训练开始，累计已用时间 %.2f 秒",
            _elapsed_offset
        )


def get_elapsed_time() -> float:
    """获取累计正式训练时间，单位为秒。"""

    if _start_time is None:
        raise RuntimeError(
            "请在正式训练前调用 start_training_timer()"
        )

    return (
        _elapsed_offset
        + time.perf_counter()
        - _start_time
    )


def get_remaining_time() -> float:
    """获取剩余训练时间，单位为秒。"""

    return max(
        0.0,
        TRAINING_BUDGET_SECONDS - get_elapsed_time()
    )


def training_budget_exceeded() -> bool:
    """判断是否已经达到 8 小时训练预算。"""

    return get_elapsed_time() >= TRAINING_BUDGET_SECONDS


# ============================================================
# SwanLab 指标上传
# ============================================================

def _log_to_swanlab(swanlab_run, log_data: Dict):
    """上传指标，使用独立且单调递增的日志 Step。"""

    global _log_step

    if swanlab_run is None:
        return

    try:

        swanlab.log(
            log_data,
            step=_log_step
        )

    except Exception as e:

        logging.error(
            "SwanLab 指标记录失败，"
            "指标已保存至本地 JSONL 日志: %s",
            e
        )

    finally:

        _log_step += 1


# ============================================================
# 训练指标记录
# ============================================================

def log_training_metrics(
    swanlab_run,
    iteration: int,
    loss: float,
    learning_rate: float,
    grad_norm: float,
    **kwargs
):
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

    log_data = {
        "train/iteration": int(iteration),
        "train/loss": float(loss),
        "train/lr": float(learning_rate),
        "train/grad_norm": float(grad_norm),

        "time/elapsed_seconds": elapsed_time,
        "time/elapsed_hours": elapsed_time / 3600,

        "train/loss_vs_time": float(loss),

        "train/within_budget": int(
            elapsed_time <= TRAINING_BUDGET_SECONDS
        )
    }

    # 额外指标不能覆盖核心实验指标
    extra_metrics = {
        key: _to_json_value(value)
        for key, value in kwargs.items()
    }

    extra_metrics.update(log_data)

    log_data = extra_metrics

    # 优先保存本地日志
    _write_local_log({
        **log_data,
        "event": "train",
        "wall_time": datetime.now().isoformat(
            timespec="milliseconds"
        )
    })

    # 上传 SwanLab
    _log_to_swanlab(swanlab_run, log_data)

    logging.info(
        "Train | iteration=%d | elapsed=%.2fs | "
        "loss=%.6f | grad_norm=%.6f | lr=%.8g",
        iteration,
        elapsed_time,
        float(loss),
        float(grad_norm),
        float(learning_rate)
    )


# ============================================================
# 验证指标记录
# ============================================================

def log_validation_metrics(
    swanlab_run,
    iteration: int,
    val_loss: float,
    val_shape,
    valid_seqs: int,
    valid_tokens: int,
    **kwargs
):
    """
    记录完整验证过程的指标。

    iteration:
        当前验证对应的训练迭代次数。

    val_loss:
        双卡汇总后的全局 Validation Loss。

    val_shape:
        完整验证数据的逻辑 Shape，
        正常情况下应为 (256, 4096)。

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
        raise ValueError(
            "val_shape 应为二维 Shape，例如 (256, 4096)"
        )

    # 检查验证数据是否满足实验要求
    valid_config_ok = (
        val_shape == (
            REQUIRED_VALID_SEQS,
            REQUIRED_SEQLEN
        )
        and int(valid_seqs) == REQUIRED_VALID_SEQS
        and 0 < int(valid_tokens)
        <= REQUIRED_VALID_SEQS * REQUIRED_SEQLEN
    )

    if not valid_config_ok:

        logging.warning(
            "验证数据配置不符合实验要求："
            "shape=%s, valid_seqs=%s, valid_tokens=%s",
            val_shape,
            valid_seqs,
            valid_tokens
        )

    log_data = {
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

        "val/within_budget": int(
            elapsed_time <= TRAINING_BUDGET_SECONDS
        )
    }

    extra_metrics = {
        key: _to_json_value(value)
        for key, value in kwargs.items()
    }

    extra_metrics.update(log_data)

    log_data = extra_metrics

    # 保存本地验证日志
    _write_local_log({
        **log_data,
        "event": "validation",
        "wall_time": datetime.now().isoformat(
            timespec="milliseconds"
        ),
        "validation_shape": list(val_shape)
    })

    # 上传 SwanLab
    _log_to_swanlab(swanlab_run, log_data)

    logging.info(
        "Validation | iteration=%d | elapsed=%.2fs | "
        "loss=%.6f | shape=%s | sequences=%d | "
        "tokens=%d",
        iteration,
        elapsed_time,
        float(val_loss),
        str(val_shape),
        valid_seqs,
        valid_tokens
    )


# ============================================================
# 结束 SwanLab 实验
# ============================================================

def finish_swanlab(swanlab_run):
    """训练结束后保存最终时间并结束 SwanLab 实验。"""

    if not _is_main_process():
        return

    if _start_time is not None:

        elapsed_time = get_elapsed_time()

        _write_local_log({
            "event": "training_finish",
            "wall_time": datetime.now().isoformat(
                timespec="milliseconds"
            ),
            "elapsed_seconds": elapsed_time,
            "elapsed_hours": elapsed_time / 3600
        })

        logging.info(
            "累计训练时间: %.6f 小时",
            elapsed_time / 3600
        )

    if swanlab_run is not None:

        try:
            swanlab.finish()

        except Exception as e:
            logging.error(
                "SwanLab 结束记录失败: %s",
                e
            )

    logging.info("SwanLab 实验记录结束")
    logging.info("本地训练日志: %s", _log_file)


# ============================================================
# 命令行参数
# ============================================================

def add_swanlab_args(parser):
    """向学生训练脚本的 ArgumentParser 添加参数。"""

    parser.add_argument(
        "--use_swanlab",
        action="store_true",
        default=True,
        help="启用 SwanLab 实验记录"
    )

    parser.add_argument(
        "--swanlab_project",
        type=str,
        default="Assignment3-DDP",
        help="SwanLab 项目名称"
    )

    parser.add_argument(
        "--swanlab_workspace",
        type=str,
        default=None,
        help="SwanLab 工作空间"
    )

    parser.add_argument(
        "--swanlab_run_name",
        type=str,
        default=None,
        help="SwanLab 实验名称"
    )

    parser.add_argument(
        "--swanlab_mode",
        type=str,
        choices=["online", "offline"],
        default=None,
        help="SwanLab 实验记录模式"
    )

    parser.add_argument(
        "--swanlab_logdir",
        type=str,
        default=None,
        help="SwanLab 本地日志目录"
    )

    parser.add_argument(
        "--eval_interval",
        type=int,
        default=500,
        help="每隔多少训练迭代执行一次验证"
    )

    parser.add_argument(
        "--valid_seqs",
        type=int,
        default=256,
        help="每次完整验证的全局序列总数"
    )

    return parser


if __name__ == "__main__":

    print(
        "这是 SwanLab 配置模块，"
        "请在 DDP 训练脚本中导入使用。"
    )
```



**<u><font style="color:#000000;">Wandb config：</font></u>****<u><font style="color:#000000;background-color:#FBDE28;"></font></u>**

```python
""" Wandb配置脚本
1. 在训练脚本中导入：from wandb_config import init_wandb, log_training_metrics, log_validation_metrics
2. 训练开始前调用 init_wandb() 初始化
3. 训练循环中调用 log_training_metrics() 记录训练指标
4. 验证时调用 log_validation_metrics() 记录验证指标
5. 训练结束后调用 finish_wandb() 结束记录 """

import logging
import time
from typing import Optional, Dict, Any


def init_wandb(
    args=None,
    model=None,
    project: str = None,
    entity: str = None,
    run_name: str = None,
    config: Dict = None,
    watch_model: bool = False, # 是否监控模型梯度（默认False）
    watch_log_freq: int = 100,
    log_config: bool = True # 是否记录训练配置（默认True，设为False则不记录超参数）
) -> Optional[Any]:

    use_wandb = getattr(args, 'use_wandb', False) if args is not None else (project is not None)
    if not use_wandb:
        logging.info("Wandb未启用")
        return None
    
    try:
        import wandb
        
        if not log_config:
            config = {}
        elif config is None and args is not None:
            config = _extract_config_from_args(args)
        elif config is None:
            config = {}
        
        if args is not None:
            project = project or getattr(args, 'wandb_project', 'ml-training')
            entity = entity or getattr(args, 'wandb_entity', None)
            run_name = run_name or getattr(args, 'wandb_run_name', None) or getattr(args, 'exp_name', None)
        
        wandb_run = wandb.init(
            project=project,
            entity=entity,
            name=run_name,
            config=config,
            resume='allow',
        )
        
        # 记录训练开始时间
        wandb_run._start_time = time.time()
        
        logging.info(f"Wandb初始化成功: {project}/{run_name}")
        logging.info(f"Wandb运行链接: {wandb_run.get_url()}")
        
        if model is not None and watch_model:
            try:
                wandb.watch(model, log='gradients', log_freq=watch_log_freq)
                logging.info(f"Wandb模型监控已启用（梯度记录频率: {watch_log_freq}步）")
            except Exception as e:
                logging.warning(f'wandb.watch 失败: {e}')
        
        return wandb_run
        
    except ImportError:
        logging.error("未安装wandb库，请运行: pip install wandb")
        return None
    except Exception as e:
        logging.warning(f"未能初始化 wandb（将继续不记录到 wandb）: {e}")
        return None


def _extract_config_from_args(args) -> Dict:
    # 从args对象中自动提取训练配置参数
    config = {}
    
    # 模型参数
    model_params = [
        'vocab_size',  
        'context_length',
        'd_model',
        'num_layers',
        'num_heads',
        'd_ff'
    ]
    for param in model_params:
        if hasattr(args, param):
            config[param] = getattr(args, param)
    
    # 训练参数
    training_params = [
        'batch_size',
        'learning_rate',
        'max_iters',
        'warmup_iters',
        'weight_decay',
        'grad_clip'
    ]
    for param in training_params:
        if hasattr(args, param):
            config[param] = getattr(args, param)
    
    # 优化器
    if hasattr(args, 'optimizer'):
        config['optimizer'] = args.optimizer
    
    # 设备和精度
    if hasattr(args, 'device'):
        config['device'] = args.device
    if hasattr(args, 'dtype'):
        config['dtype'] = args.dtype
    
    # 验证配置
    if hasattr(args, 'eval_interval'):
        config['eval_interval'] = args.eval_interval
    if hasattr(args, 'num_eval_batches'):
        config['num_eval_batches'] = args.num_eval_batches
    
    return config


def log_training_metrics(
    wandb_run,
    iteration: int,
    loss: float,
    learning_rate: float,
    elapsed_time: Optional[float] = None,
    **kwargs # 其他自定义指标（如cpu_percent, gpu_mem等）
):
    if wandb_run is None:
        return
    
    try:
        import wandb
        
        log_data = {
            'train/loss': loss,
            'train/lr': learning_rate,
            'train/iteration': iteration,
        }
        
        # 自动计算elapsed_time
        if elapsed_time is None and hasattr(wandb_run, '_start_time'):
            elapsed_time = time.time() - wandb_run._start_time
        
        if elapsed_time is not None:
            log_data['train/loss_vs_time'] = loss
            log_data['time/elapsed_hours'] = elapsed_time / 3600
            log_data['time/elapsed_seconds'] = elapsed_time
        
        log_data.update(kwargs)
        wandb.log(log_data, step=iteration)
        
    except Exception as e:
        logging.warning(f"记录训练指标到wandb失败: {e}")


def log_validation_metrics(
    wandb_run,
    iteration: int,
    val_loss: float,
    elapsed_time: Optional[float] = None,
    train_losses: list = None,
    val_losses: list = None,
    train_iterations: list = None,
    val_iterations: list = None,
    **kwargs
):
    if wandb_run is None:
        return
    
    try:
        import wandb
        
        log_data = {
            'val/loss': val_loss,
            'val/iteration': iteration,
        }
        
        if elapsed_time is None and hasattr(wandb_run, '_start_time'):
            elapsed_time = time.time() - wandb_run._start_time
        
        if elapsed_time is not None:
            log_data['val/loss_vs_time'] = val_loss
            log_data['time/elapsed_hours'] = elapsed_time / 3600
            log_data['time/elapsed_seconds'] = elapsed_time
        
        # 自动绘制并上传loss曲线图
        if train_losses is not None and val_losses is not None:
            try:
                import matplotlib.pyplot as plt
                import io
                from PIL import Image
                
                # 图1: X轴是迭代次数
                plt.figure(figsize=(10, 6))
                if train_iterations is not None:
                    plt.plot(train_iterations, train_losses, label='Train Loss', alpha=0.6)
                else:
                    plt.plot(train_losses, label='Train Loss', alpha=0.6)
                
                if val_iterations is not None:
                    plt.plot(val_iterations, val_losses, label='Validation Loss', alpha=0.6)
                else:
                    plt.plot(val_losses, label='Validation Loss', alpha=0.6)
                
                plt.xlabel('Iteration')
                plt.ylabel('Loss')
                plt.title('Training Loss Curves')
                plt.legend()
                plt.grid(True, alpha=0.3)
                
                buf = io.BytesIO()
                plt.savefig(buf, format='png', dpi=100, bbox_inches='tight')
                buf.seek(0)
                log_data['plots/loss_curves'] = wandb.Image(Image.open(buf))
                plt.close()
                
                # 图2: X轴是时间（小时）
                if hasattr(wandb_run, '_start_time'):
                    plt.figure(figsize=(10, 6))
                    
                    # 计算每个点的时间
                    current_time = time.time() - wandb_run._start_time
                    train_times = [current_time / 3600] * len(train_losses)
                    val_times = [current_time / 3600] * len(val_losses)
                    
                    if train_iterations is not None:
                        plt.plot(train_times, train_losses, label='Train Loss', alpha=0.6)
                    if val_iterations is not None:
                        plt.plot(val_times, val_losses, label='Validation Loss', alpha=0.6)
                    
                    plt.xlabel('Time (hours)')
                    plt.ylabel('Loss')
                    plt.title('Training Loss vs Time')
                    plt.legend()
                    plt.grid(True, alpha=0.3)
                    
                    buf_time = io.BytesIO()
                    plt.savefig(buf_time, format='png', dpi=100, bbox_inches='tight')
                    buf_time.seek(0)
                    log_data['plots/loss_vs_time'] = wandb.Image(Image.open(buf_time))
                    plt.close()
                
            except Exception as e:
                logging.warning(f"绘制loss曲线失败: {e}")
        
        log_data.update(kwargs)
        wandb.log(log_data, step=iteration)
        
    except Exception as e:
        logging.warning(f"记录验证指标到wandb失败: {e}")


def finish_wandb(wandb_run):
    if wandb_run is None:
        return
    
    try:
        import wandb
        wandb.finish()
        logging.info("Wandb运行已结束")
    except Exception as e:
        logging.warning(f"结束wandb运行失败: {e}")


def add_wandb_args(parser):
    parser.add_argument('--use_wandb', action='store_true',
                       help='启用 Weights & Biases 日志')
    parser.add_argument('--wandb_project', type=str, default='transformer',
                       help='wandb 项目名')
    parser.add_argument('--wandb_entity', type=str, default=None,
                       help='wandb 团队/用户名')
    parser.add_argument('--wandb_run_name', type=str, default=None,
                       help='wandb 运行名（可选）')
    parser.add_argument('--eval_interval', type=int, default=500,
                       help='验证间隔（每N次迭代验证一次）')
    parser.add_argument('--num_eval_batches', type=int, default=50,
                       help='验证时采样的batch数量')
    
    return parser


if __name__ == '__main__':
    print("这是一个wandb配置模块，请在你的训练脚本中导入使用")

```

# <font style="color:#000000;">TP & PP backward implementation</font>
```python
def tensor_parallelism():
    # Sharding strategy: each rank gets part of each layer, transfer all data/activations
    world_size = len(os.environ.get("CUDA_VISIBLE_DEVICES").split(',')) if os.environ.get("CUDA_VISIBLE_DEVICES") else 1
    data = generate_sample_data()
    spawn(tensor_parallelism_main, world_size=world_size, data=data, num_layers=world_size*2)


def tensor_parallelism_main(rank: int, world_size: int, data: torch.Tensor, num_layers: int):
    setup(rank, world_size)

    data = data.to(get_device(rank))
    batch_size = data.size(0)  
    num_dim = data.size(1)  
    local_num_dim = int_divide(num_dim, world_size)  # Shard `num_dim`  

    # Create model (each rank gets 1/world_size of the parameters)
    params = [get_init_params(num_dim, local_num_dim, rank) for i in range(num_layers)]

    # Forward pass
    x = data
    for i in range(num_layers):
        # Compute activations (batch_size x local_num_dim)
        x = x @ params[i]  # Note: this is only on a slice of the parameters
        x = F.gelu(x)
        if i == num_layers - 1:
             print(f"[tensor_parallelism] Rank {rank}: forward pass produced partial activations {summarize_tensor(x)}", flush=True)

        # Allocate memory for activations (world_size x batch_size x local_num_dim)
        activations = [torch.empty(batch_size, local_num_dim, device=get_device(rank)) for _ in range(world_size)]

        # Send activations via all gather
        dist.all_gather(tensor_list=activations, tensor=x, async_op=False)

        # Concatenate them to get batch_size x num_dim
        x = torch.cat(activations, dim=1)

    print(f"[tensor_parallelism] Rank {rank}: forward pass produced activations {summarize_tensor(x)}", flush=True)

    # Backward pass: homework exercise

    cleanup()
```

```python
def pipeline_parallelism():
    # Sharding strategy: each rank gets subset of layers, transfer all data/activations
    world_size = len(os.environ.get("CUDA_VISIBLE_DEVICES").split(',')) if os.environ.get("CUDA_VISIBLE_DEVICES") else 1
    data = generate_sample_data()
    spawn(pipeline_parallelism_main, world_size=2, data=data, num_layers=4, num_micro_batches=4)


def pipeline_parallelism_main(rank: int, world_size: int, data: torch.Tensor, num_layers: int, num_micro_batches: int):
    setup(rank, world_size)

    # Use all the data
    data = data.to(get_device(rank))
    batch_size = data.size(0)  
    num_dim = data.size(1)  

    # Split up layers
    local_num_layers = int_divide(num_layers, world_size)  

    # Each rank gets a subset of layers
    local_params = [get_init_params(num_dim, num_dim, rank) for i in range(local_num_layers)]

    # Forward pass

    # Break up into micro batches to minimize the bubble
    micro_batch_size = int_divide(batch_size, num_micro_batches) 
    if rank == 0:
        # The data
        micro_batches = data.chunk(chunks=num_micro_batches, dim=0)
    else:
        # Allocate memory for activations
        micro_batches = [torch.empty(micro_batch_size, num_dim, device=get_device(rank)) for _ in range(num_micro_batches)]
    # 多进程分布式训练中，额外注意分支逻辑中不要有同步点，否则会导致进程hang住

    for x in micro_batches:
        # Get activations from previous rank
        if rank - 1 >= 0:
            dist.recv(tensor=x, src=rank - 1)

        # Compute layers assigned to this rank
        for param in local_params:
            x = x @ param
            x = F.gelu(x)

        # Send to the next rank
        if rank + 1 < world_size:
            print(f"[pipeline_parallelism] Rank {rank}: sending {summarize_tensor(x)} to rank {rank + 1}", flush=True)
            dist.send(tensor=x, dst=rank + 1)

    # Not handled: overlapping communication/computation to eliminate pipeline bubbles

    # Backward pass: homework exercise

    cleanup()
```

<font style="color:#000000;">基于上述 TP&PP 代码框架，实现自己的 backward，在相同数据下与单卡实现进行梯度的 allclose 对比。</font>

## <font style="color:#000000;">Base Models</font>
```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, bias: bool = True):
        super().__init__()
        assert d_model % n_heads == 0, "d_model 必须能被 n_heads 整除"
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        # Q / K / V: d_model -> d_model
        self.q_proj = nn.Linear(d_model, d_model, bias=bias)
        self.k_proj = nn.Linear(d_model, d_model, bias=bias)
        self.v_proj = nn.Linear(d_model, d_model, bias=bias)

        # 输出投影
        self.out_proj = nn.Linear(d_model, d_model, bias=bias)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None = None,  # 需要可以传 mask，可选
    ) -> torch.Tensor:
        """
        x: [B, T, d_model]
        attn_mask: 可选，形状可以是 [B, 1, T, T] 或 [1, 1, T, T]，
                   被加到 scores 上（例如 -inf 做 causal mask）
        return: [B, T, d_model]
        """
        B, T, D = x.shape
        assert D == self.d_model

        # 1) 线性投影
        q = self.q_proj(x)  # [B, T, D]
        k = self.k_proj(x)  # [B, T, D]
        v = self.v_proj(x)  # [B, T, D]

        # 2) 拆成多头: [B, T, D] -> [B, n_heads, T, d_head]
        def split_heads(t: torch.Tensor) -> torch.Tensor:
            return t.view(B, T, self.n_heads, self.d_head).transpose(1, 2).contiguous()

        q = split_heads(q)
        k = split_heads(k)
        v = split_heads(v)
        # q, k, v: [B, n_heads, T, d_head]

        # 3) scaled dot-product attention
        scale = 1.0 / math.sqrt(self.d_head)
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale  # [B, n_heads, T, T]

        if attn_mask is not None:
            # attn_mask 广播到 [B, n_heads, T, T]，约定：mask 里的 -inf 或非常小值会把位置屏蔽掉
            scores = scores + attn_mask

        # 数值稳定性
        scores = scores - scores.amax(dim=-1, keepdim=True)
        attn = F.softmax(scores, dim=-1)

        # 4) 加权 V
        y = torch.matmul(attn, v)  # [B, n_heads, T, d_head]

        # 5) 合并多头: [B, n_heads, T, d_head] -> [B, T, D]
        y = y.transpose(1, 2).contiguous().view(B, T, D)

        # 6) 输出线性
        out = self.out_proj(y)  # [B, T, d_model]
        return out


class FFN(nn.Module):
    def __init__(self, d_model: int, d_ff: int, bias: bool = True):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff, bias=bias)
        self.fc2 = nn.Linear(d_ff, d_model, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = F.gelu(x)
        x = self.fc2(x)
        return x


class AttentionBlock(nn.Module):
    """
    一个简单的 Transformer Block：
    pre-LN + 残差，方便学生在这个基础上做 TP。
    """

    def __init__(self, d_model: int, n_heads: int, d_ff: int, bias: bool = True):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads, bias=bias)
        self.ffn = FFN(d_model, d_ff, bias=bias)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Self-Attention
        h = self.ln1(x)
        h = self.attn(h, attn_mask=attn_mask)
        x = x + h

        # FFN
        h2 = self.ln2(x)
        h2 = self.ffn(h2)
        x = x + h2
        return x
    

class EightLayerMLP(nn.Module):
    """
    MLP with 8 layers: d_hidden -> d_hidden, with GELU activations in between.
    """

    def __init__(self, d_hidden: int, n_layers: int = 8, bias: bool = True):
        super().__init__()
        self.d_hidden = d_hidden
        self.n_layers = n_layers

        self.linears = nn.ModuleList(
            [nn.Linear(d_hidden, d_hidden, bias=bias) for _ in range(n_layers)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for linear in self.linears:
            x = linear(x)
            x = F.gelu(x)
        return x


def to_fp32_numpy(t: torch.Tensor) -> np.ndarray:
    return t.detach().float().cpu().numpy()

def save_data(x, out, model, filename: str):
    data_to_save = {}

    for name, param in zip(['x', 'out'], [x, out]):
        data_to_save[name] = to_fp32_numpy(param)         
        print(f"{name}: min={data_to_save[name].min():.4f}, max={data_to_save[name].max():.4f}")

    for name, param in model.named_parameters():
        data_to_save[name] = to_fp32_numpy(param)
        data_to_save[f"{name}_grad"] = to_fp32_numpy(param.grad)
        print(f"{name}: min={data_to_save[name].min():.4f}, max={data_to_save[name].max():.4f}")
        print(f"{name}_grad: min={data_to_save[f'{name}_grad'].min():.4f}, max={data_to_save[f'{name}_grad'].max():.4f}")

    np.savez(filename, **data_to_save)
    print(f"Saved fp32 inputs & params to: {filename}")
    print("Keys:", list(data_to_save.keys()))


def _test_attention_block():
    torch.manual_seed(2025)
    device = "cuda:0"
    B, T, d_model, d_ff, n_heads = 4, 1024, 1024, 4096, 16

    block = AttentionBlock(d_model, n_heads, d_ff, bias=False).to(device=device, dtype=torch.float32)
    x = torch.randn(B, T, d_model, device=device, dtype=torch.float32)
    x.requires_grad_(True)

    out = block(x)
    loss = out.sum()
    loss.backward()

    # print("out:", out[0, 0, :5])
    # print("x.grad:", x.grad[0, 0, :5])
    save_data(x, out, block, "attention_block_fp32.npz")
    print()

def _test_eight_layer_mlp():
    torch.manual_seed(2025)
    device = "cuda:0"
    B, D = 32, 8192

    mlp = EightLayerMLP(d_hidden=D, n_layers=8, bias=False).to(device=device, dtype=torch.float32)

    x = torch.randn(B, D, device=device, dtype=torch.float32, requires_grad=True)
    out = mlp(x)
    loss = out.sum() * 1e3
    loss.backward()

    # print("out[0,:5]:", out[0, :5])
    # print("x.grad[0,:5]:", x.grad[0, :5])
    # print("loss:", loss.item())
    save_data(x, out, mlp, "mlp_fp32.npz")
    print()


if __name__ == "__main__":
    _test_attention_block()
    _test_eight_layer_mlp()

```

+ TP: 一个 Transformer Block（Multi-head Attention + FFN）
    - 实现经典的 Transformer Block 的 row/column TP 策略
    - GeLU 可以不 TP
+ PP：一个 8 层带 GeLU 激活的 MLP
+ 共同要求：
    - 精度测试数据使用 float32 数据类型，大家可以自由选择实现模型的精度，例如使用低精度 tf32/bf16 来提升速度，<font style="color:#df2a3f;">但测试精度和测试效率时只能选择同一数据类型，不能前者用高精度、后者用低精度</font>
    - 关注 base models 细节，例如取消了所有 Linear 层的 bias 参数，实现的模型需要和 base model 完全一致
    - 从零开始实现，不使用 torch 实现的 gelu/Linear 等函数模块；如违规，作业最高只获得30%的分数(不确定能否使用时先群里讨论)
    - 在 2 × NVIDIA A100-SXM4-80GB GPU 上完成所有计算。每个实验任务仅允许使用分配的两张 GPU，不得占用其他学生的 GPU 资源。
+ _评测数据：_
    - _/mnt/mnt/zjdx/data/3-parallel-data 目录下的 attention_block_fp32.npz 以及 mlp_fp32.npz_
    - _输入数据：x & weights_
    - _输出数据：out & weights.grad_
+ _交付/mnt/mnt/zjdx/data/hw3/{group_name}.py，包含以下两个函数_
    - _tensor_parallelism_main 函数_
    - _pipeline_parallelism_main 函数_
    - _例如/mnt/mnt/zjdx/data/hw3/zhangsanlisi.py_
+ 评分规则：
    - 效率定基础分(根据效率排名赋分)
    - 精度定系数(测一个配置点)：对于所有输出 tensor 进行精度对比，然后取平均
        * 采用allclose(actual, expected, atol=eps, rtol=0) 要求单个 Tensor 中所有元素的绝对误差均不超过对应阈值。TP 和 PP 分别只测试一个固定精度配置点，每个输出 Tensor 独立计算精度系数（通过 1e-3 为 1.0，通过 1e-2 为 0.7，通过 1e-1 为 0.4，否则为 0.1），最后取所有输出 Tensor 精度系数的算术平均。

```python
import os
def tensor_parallelism_main(
    rank: int,
    world_size: int,
    input: dict,
    config: dict
):
    """
    可以通过 input/config 两种方式初始化模型：

    1) input: dict(str, torch.Tensor)
       包含全部输入数据 tensor（on CPU），
       用于精度测试时的初始化。

    2) config: dict(str, int)
       包含模型超参数，用于性能测试时
       的输入及模型初始化。

    input 与 config 同时只有一个有效值，
    另一个必须为 None。

    Benchmarking 时：

    - GPU: 2 × NVIDIA A100-SXM4-80GB
    - world_size = 2
    - config = {
        "B": 16,
        "T": 2048,
        "d_model": 8192,
        "d_ff": 8192 * 4,
        "n_heads": 32
      }
    """

    torch.random.manual_seed(2026 * rank)

    # init model and data from input/config

    # forward & backward

    if input is not None and rank == 0:
        # 收集所有输出结果，包括 out 和所有参数梯度
        # 格式与 input 对应，dtype=float32
    
        data_to_save = {}
    
        # TODO: 收集 out 和所有参数梯度
    
        result_path = os.environ["TPPP_RESULT_PATH"]
    
        np.savez(result_path, **data_to_save)
            

def pipeline_parallelism_main(
    rank: int,
    world_size: int,
    input: dict,
    config: dict,
    num_micro_batches: int = 4
):
    """
    input/config 规则同 TP。

    精度测试时：

    - world_size = 2
    - num_micro_batches = 4

    Benchmarking 时：

    - GPU: 2 × NVIDIA A100-SXM4-80GB
    - world_size = 2
    - config = {
        "B": 65536,
        "D": 16384
      }
    - n_layers = 8
    - num_micro_batches = 1024
    - micro_batch_size = 64

    每张 GPU 负责 4 层 MLP。
    """

    torch.random.manual_seed(2026 * rank)

    # init model and data from input/config

    # forward & backward

    if input is not None and rank == 0:
        # 收集所有输出结果，包括 out 和所有参数梯度
        # 格式与 input 对应，dtype=float32
    
        data_to_save = {}
    
        # TODO: 收集 out 和所有参数梯度
    
        result_path = os.environ["TPPP_RESULT_PATH"]
    
        np.savez(result_path, **data_to_save)

def get_init_params(
    num_inputs: int,
    num_outputs: int,
    rank: int,
    dtype
):
    weight = torch.randn(
        num_inputs,
        num_outputs,
        device=f"cuda:{rank}",
        dtype=dtype
    ) / math.sqrt(num_outputs)

    return weight.requires_grad_(True)
```

+ <font style="color:#df2a3f;">评测脚本：tppp_benchmarking.py</font>

```python
#!/usr/bin/env python3
"""Assignment 3 TP/PP benchmark. 
"""
import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import signal
import socket
import statistics
import subprocess
import sys
import time
import tempfile

import numpy as np
import torch
import torch.multiprocessing as mp

CONFIG = {'tp': {'B':16,'T':2048,'d_model':8192,'d_ff':32768,'n_heads':32},
          'pp': {'B':65536,'D':16384}}
FILES = {'tp':'attention_block_fp32.npz','pp':'mlp_fp32.npz'}
TIERS = [(1e-3,1.0),(1e-2,0.7),(1e-1,0.4)]


def worker(rank, submission, task, mode, reference, result, trial_dir):
    torch.cuda.set_device(rank)
    sys.path.insert(0, str(Path(submission).parent))
    spec = importlib.util.spec_from_file_location('student_submission', submission)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    inputs = None
    config = None
    if mode == 'accuracy':
        with np.load(reference, allow_pickle=False) as z:
            inputs = {k: torch.from_numpy(z[k]) for k in z.files
                      if k != 'out' and not k.endswith('_grad')}
        os.environ['TPPP_RESULT_PATH'] = result
    else:
        config = dict(CONFIG[task])
        os.environ.pop('TPPP_RESULT_PATH', None)
    fn = getattr(module, 'tensor_parallelism_main' if task == 'tp' else 'pipeline_parallelism_main')
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    # File rendezvous: synchronize worker starts without taking ownership of NCCL.
    directory = Path(trial_dir)
    (directory / f'ready-{rank}').touch()
    while not all((directory / f'ready-{r}').exists() for r in range(2)):
        time.sleep(0.01)
    start = time.perf_counter()
    if task == 'tp':
        fn(rank, 2, inputs, config)
    else:
        fn(rank, 2, inputs, config, num_micro_batches=4 if mode == 'accuracy' else 1024)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    stats = {'rank':rank,'seconds':elapsed,
             'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,
             'peak_reserved_gib':torch.cuda.max_memory_reserved()/2**30}
    (directory / f'rank-{rank}.json').write_text(json.dumps(stats))


def launch(args, task, mode, directory):
    directory.mkdir(parents=True, exist_ok=False)
    result = directory / 'student_result.npz'
    reference = Path(args.data_dir).resolve() / FILES[task]
    env = os.environ.copy()
    env['MASTER_ADDR'] = '127.0.0.1'
    # Free port selection has a small race; evaluate jobs sequentially.
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        env['MASTER_PORT'] = str(sock.getsockname()[1])
    env.setdefault('TORCH_NCCL_ASYNC_ERROR_HANDLING','1')
    cmd = [sys.executable, str(Path(__file__).resolve()), '--worker',
           str(Path(args.student_file).resolve()), task, mode, str(reference),
           str(result), str(directory)]
    with (directory / 'process.log').open('w') as log:
        proc = subprocess.Popen(cmd, env=env, cwd=directory, stdout=log,
                                stderr=subprocess.STDOUT, start_new_session=True)
        try:
            rc = proc.wait(timeout=args.timeout)
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
            raise
    if rc:
        raise RuntimeError(f'Worker exit {rc}; see {directory / "process.log"}')
    ranks = [json.loads((directory / f'rank-{r}.json').read_text()) for r in range(2)]
    return {'seconds':max(r['seconds'] for r in ranks),'ranks':ranks}, result


def compare(reference, result):
    details = {}
    with np.load(reference, allow_pickle=False) as ref, np.load(result, allow_pickle=False) as got:
        keys = sorted(k for k in ref.files if k == 'out' or k.endswith('_grad'))
        if not keys:
            raise ValueError('No reference outputs')
        for key in keys:
            a = ref[key]
            if key not in got.files:
                details[key] = {'coefficient':0.1,'error':'missing'}
                continue
            b = got[key]
            if a.shape != b.shape or b.dtype != np.float32:
                details[key] = {'coefficient':0.1,'error':'shape or dtype mismatch'}
                continue
            coefficient = 0.1
            passed = {str(t): True for t,_ in TIERS}
            max_abs = 0.0
            # Chunk comparisons to avoid allocating several GiB of temporaries.
            af, bf = a.reshape(-1), b.reshape(-1)
            for i in range(0, af.size, 1_000_000):
                x,y = af[i:i+1_000_000],bf[i:i+1_000_000]
                if not np.isfinite(x).all() or not np.isfinite(y).all():
                    passed = {str(t):False for t,_ in TIERS}
                    max_abs = None
                    break
                max_abs = max(max_abs, float(np.max(np.abs(y.astype(np.float64)-x))))
                for tol,_ in TIERS:
                    passed[str(tol)] &= bool(np.allclose(y,x,rtol=0.0,atol=tol))
            for tol,score in TIERS:
                if passed[str(tol)]:
                    coefficient = score
                    break
            details[key] = {'coefficient':coefficient,'allclose':passed,'max_abs_error':max_abs}
    return {'precision_coefficient':statistics.mean(d['coefficient'] for d in details.values()),
            'per_tensor':details}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--student-file',required=True)
    p.add_argument('--data-dir',default='/data/3-parallel-data')
    p.add_argument('--output-dir',default='/mnt/mnt/zjdx/data/intermediate/tppp-results')
    p.add_argument('--task',choices=['tp','pp','both'],default='both')
    p.add_argument('--warmup',type=int,default=1)
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--timeout',type=int,default=900,help='seconds per trial, including startup')
    p.add_argument('--skip-accuracy',action='store_true')
    p.add_argument('--skip-performance',action='store_true')
    args=p.parse_args()
    if args.warmup<0 or args.repeats<1 or args.timeout<1 or (args.skip_accuracy and args.skip_performance):
        p.error('invalid trial settings')
    if os.geteuid()==0:
        p.error('Do not execute student submissions as root; use an unprivileged evaluation account.')
    if not Path(args.student_file).is_file():
        p.error('student file not found')
    if torch.cuda.device_count()!=2:
        p.error('Expose exactly two GPUs using CUDA_VISIBLE_DEVICES')
    base=Path(args.output_dir).resolve(); base.mkdir(parents=True,exist_ok=True)
    out=Path(tempfile.mkdtemp(prefix=Path(args.student_file).stem+'-',dir=base))
    report={'student_file':str(Path(args.student_file).resolve()),'world_size':2,
            'gpus':[torch.cuda.get_device_name(i) for i in range(2)],'results':{},
            'timing_scope':'max of two rank worker wall times; setup/init/forward/backward/cleanup included; fresh processes each trial',
            'accuracy_rule':'mean per-output tensor coefficient; atol=tolerance, rtol=0'}
    def save():
        (out/'benchmark_report.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    for task in (['tp','pp'] if args.task=='both' else [args.task]):
        record=report['results'][task]={}
        if not args.skip_accuracy:
            try:
                stats,result=launch(args,task,'accuracy',out/f'{task}-accuracy')
                record['accuracy']={'status':'ok',**compare(Path(args.data_dir)/FILES[task],result),'trial':stats}
            except Exception as e:
                record['accuracy']={'status':'failed','error':str(e)}
            save()
        if not args.skip_performance:
            trials=[]; warmups=[]
            try:
                for i in range(args.warmup+args.repeats):
                    stats,_=launch(args,task,'performance',out/f'{task}-perf-{i}')
                    (warmups if i<args.warmup else trials).append(stats)
                    print(task, i, stats,flush=True)
                record['performance']={'status':'ok','config':CONFIG[task],
                    'num_micro_batches':1024 if task=='pp' else None,
                    'median_seconds':statistics.median(t['seconds'] for t in trials),
                    'warmups':warmups,'trials':trials}
            except Exception as e:
                record['performance']={'status':'failed','error':str(e),'trials':trials,'warmups':warmups}
            save()
    print(json.dumps(report,indent=2)); print('Report:',out/'benchmark_report.json')
    return int(any(v['status']=='failed' for r in report['results'].values() for v in r.values()))


if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--worker':
        mp.spawn(worker,args=tuple(sys.argv[2:]),nprocs=2,join=True)
    else:
        sys.exit(main())

```

<details class="lake-collapse"><summary id="u606ea41d"><span class="ne-text">测试数据明细</span></summary><p id="u48a80cd1" class="ne-p"><span class="ne-text">x: min=-4.9706, max=4.8391</span></p><p id="u985ccd05" class="ne-p"><span class="ne-text">out: min=-5.0560, max=4.9687</span></p><p id="u4a23fc1c" class="ne-p"><span class="ne-text">ln1.weight: min=1.0000, max=1.0000</span></p><p id="u5681b963" class="ne-p"><span class="ne-text">ln1.weight_grad: min=-109.1459, max=128.9334</span></p><p id="u03fc7c2f" class="ne-p"><span class="ne-text">ln1.bias: min=0.0000, max=0.0000</span></p><p id="u3d465229" class="ne-p"><span class="ne-text">ln1.bias_grad: min=-3774.6006, max=4387.1670</span></p><p id="u27eb73d8" class="ne-p"><span class="ne-text">ln2.weight: min=1.0000, max=1.0000</span></p><p id="uc4f0fe44" class="ne-p"><span class="ne-text">ln2.weight_grad: min=-85.5414, max=59.1827</span></p><p id="u5525b1ba" class="ne-p"><span class="ne-text">ln2.bias: min=0.0000, max=0.0000</span></p><p id="u0c49fb24" class="ne-p"><span class="ne-text">ln2.bias_grad: min=-2198.4604, max=2155.7527</span></p><p id="u1b103cd0" class="ne-p"><span class="ne-text">attn.q_proj.weight: min=-0.0312, max=0.0312</span></p><p id="ud00ca6a8" class="ne-p"><span class="ne-text">attn.q_proj.weight_grad: min=-6.1076, max=6.1396</span></p><p id="u8ef1d1fb" class="ne-p"><span class="ne-text">attn.k_proj.weight: min=-0.0312, max=0.0312</span></p><p id="u7aa54daf" class="ne-p"><span class="ne-text">attn.k_proj.weight_grad: min=-5.2478, max=5.7022</span></p><p id="u07db0b0a" class="ne-p"><span class="ne-text">attn.v_proj.weight: min=-0.0312, max=0.0312</span></p><p id="u768647f9" class="ne-p"><span class="ne-text">attn.v_proj.weight_grad: min=-408.1255, max=415.7727</span></p><p id="ubf69bd48" class="ne-p"><span class="ne-text">attn.out_proj.weight: min=-0.0312, max=0.0312</span></p><p id="ufd34c160" class="ne-p"><span class="ne-text">attn.out_proj.weight_grad: min=-182.0162, max=232.7433</span></p><p id="u70694e27" class="ne-p"><span class="ne-text">ffn.fc1.weight: min=-0.0312, max=0.0312</span></p><p id="u187acb23" class="ne-p"><span class="ne-text">ffn.fc1.weight_grad: min=-207.3446, max=211.7830</span></p><p id="u1ef80f66" class="ne-p"><span class="ne-text">ffn.fc2.weight: min=-0.0156, max=0.0156</span></p><p id="u0f5836a0" class="ne-p"><span class="ne-text">ffn.fc2.weight_grad: min=381.3049, max=576.0583</span></p><p id="uf382d867" class="ne-p"><span class="ne-text">Saved bf16 inputs &amp; params to: attention_block_fp32.npz</span></p><p id="u8e806d98" class="ne-p"><span class="ne-text">Keys: ['x', 'out', 'ln1.weight', 'ln1.weight_grad', 'ln1.bias', 'ln1.bias_grad', 'ln2.weight', 'ln2.weight_grad', 'ln2.bias', 'ln2.bias_grad', 'attn.q_proj.weight', 'attn.q_proj.weight_grad', 'attn.k_proj.weight', 'attn.k_proj.weight_grad', 'attn.v_proj.weight', 'attn.v_proj.weight_grad', 'attn.out_proj.weight', 'attn.out_proj.weight_grad', 'ffn.fc1.weight', 'ffn.fc1.weight_grad', 'ffn.fc2.weight', 'ffn.fc2.weight_grad']</span></p><p id="u814e8b43" class="ne-p"><br></p><p id="uf3870a91" class="ne-p"><span class="ne-text">x: min=-4.4814, max=4.7342</span></p><p id="u19541590" class="ne-p"><span class="ne-text">out: min=-0.0003, max=0.0002</span></p><p id="u338ab78a" class="ne-p"><span class="ne-text">linears.0.weight: min=-0.0110, max=0.0110</span></p><p id="ub6ff21a0" class="ne-p"><span class="ne-text">linears.0.weight_grad: min=-9.8917, max=9.0857</span></p><p id="uad038c20" class="ne-p"><span class="ne-text">linears.1.weight: min=-0.0110, max=0.0110</span></p><p id="ud10b49c6" class="ne-p"><span class="ne-text">linears.1.weight_grad: min=-12.7439, max=15.4155</span></p><p id="u7bdb02fc" class="ne-p"><span class="ne-text">linears.2.weight: min=-0.0110, max=0.0110</span></p><p id="ub7c3be6d" class="ne-p"><span class="ne-text">linears.2.weight_grad: min=-18.5076, max=20.3607</span></p><p id="u6f7b4759" class="ne-p"><span class="ne-text">linears.3.weight: min=-0.0110, max=0.0110</span></p><p id="u43a71830" class="ne-p"><span class="ne-text">linears.3.weight_grad: min=-20.1172, max=21.0355</span></p><p id="uc9b6671f" class="ne-p"><span class="ne-text">linears.4.weight: min=-0.0110, max=0.0110</span></p><p id="u13f3b111" class="ne-p"><span class="ne-text">linears.4.weight_grad: min=-22.4746, max=22.7017</span></p><p id="u03d2ea76" class="ne-p"><span class="ne-text">linears.5.weight: min=-0.0110, max=0.0110</span></p><p id="ua50c9ae0" class="ne-p"><span class="ne-text">linears.5.weight_grad: min=-20.6176, max=23.5759</span></p><p id="u4ae65ddf" class="ne-p"><span class="ne-text">linears.6.weight: min=-0.0110, max=0.0110</span></p><p id="u9335a5ab" class="ne-p"><span class="ne-text">linears.6.weight_grad: min=-20.3372, max=19.9608</span></p><p id="u53de1571" class="ne-p"><span class="ne-text">linears.7.weight: min=-0.0110, max=0.0110</span></p><p id="u0bca333c" class="ne-p"><span class="ne-text">linears.7.weight_grad: min=-5.1309, max=5.3119</span></p><p id="u7e0382f1" class="ne-p"><span class="ne-text">Saved bf16 inputs &amp; params to: mlp_fp32.npz</span></p><p id="u3d6cc85b" class="ne-p"><span class="ne-text">Keys: ['x', 'out', 'linears.0.weight', 'linears.0.weight_grad', 'linears.1.weight', 'linears.1.weight_grad', 'linears.2.weight', 'linears.2.weight_grad', 'linears.3.weight', 'linears.3.weight_grad', 'linears.4.weight', 'linears.4.weight_grad', 'linears.5.weight', 'linears.5.weight_grad', 'linears.6.weight', 'linears.6.weight_grad', 'linears.7.weight', 'linears.7.weight_grad']</span></p></details>