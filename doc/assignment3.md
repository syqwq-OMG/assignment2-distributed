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

# Distributed Data Parallel Training
xl/2.7B 模型，<font style="color:#DF2A3F;">4 * GPU（后续敲定）</font>，OpenWebText 数据集训练 8 小时，实现最小的 valid loss，可以参考以下优化技巧： 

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
    return t.detach().cpu().numpy()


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
    print(f"Saved bf16 inputs & params to: {filename}")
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
    - 在 <font style="color:#DF2A3F;">4*GPU（具体型号、infra 待确定）</font>上完成所有计算
+ _评测数据：_
    - _/ai/data/3-parallel-data 目录下的 attention_block_fp32.npz 以及 mlp_fp32.npz_
    - _输入数据：x & weights_
    - _输出数据：out & weights.grad_
+ _交付/ai/data/hw3/{group_name}.py，包含以下两个函数_
    - _tensor_parallelism_main 函数_
    - _pipeline_parallelism_main 函数_
    - _例如/ai/data/hw3/zhangsanlisi.py_
+ 评分规则：
    - 效率定基础分(根据效率排名赋分)
    - 精度定系数(测一个配置点)：对于所有输出 tensor 进行精度对比，然后取平均，精度系数如下：
        * 通过 1e-3: 1
        * 通过 1e-2: 0.7
        * 通过 1e-1: 0.4
        * 否则：0.1
+ ~~<font style="color:#df2a3f;">评测脚本：tppp_benchmarking.py</font>~~

```python
def tensor_parallelism_main(rank: int, world_size: int, input: dict, config: dict):
    """
    可以通过input/config两种方式初始化模型：
    1) input: dict(str, torch.Tensor), 包含全部输入数据tensor（on cpu），用于测试准确性时的初始化
    2) config: dict(str, int), 包含模型超参数，使用下方 get_init_params() 函数进行输入以及模型初始化
        config 传入 {}
    input与config同时只有1个有效值，另一个必为 None

    benchmarking时：
    - config 传入 {'B'=8, 'T'=2048, 'd_model'=8192, 'd_ff'=8192 * 4, 'n_heads'=32}
    该组参数下单卡40G会CUDA OOM，将d_model减到4096后单卡运行时间为3.78s，供参考
    """

    torch.random.manual_seed(2026 * rank)  # For reproducibility
    # init model and data from input/config
    # forward & backward

    if input and rank == 0:
        # 将所有输出结果写到当前目录 {your_name}.npz，格式同input（dtype=float32）
        data_to_save = {}
        np.savez(f"{your_name}_tp.npz", **data_to_save)
        

def pipeline_parallelism_main(rank: int, world_size: int, input: dict, config: dict, num_micro_batches: int = 4):
    """
    input/config 规则同上；
    
    benchmarking时：
    - config 传入 {'B': 32768, 'D': 16384}，该组参数下单卡40G会CUDA OOM
    - num_micro_batches 传入 1024
    - 将B减半后，{'B': 16384, 'D': 16384}的单卡运行时间为14s，供参考
    """
    
    torch.random.manual_seed(2026 * rank)  # For reproducibility
    # init model and data from input/config
    # forward & backward
    
    if input and rank == 0:
        # 将所有输出结果写到当前目录 {your_name}.npz，格式同input（dtype=float32）
        data_to_save = {}
        np.savez(f"{your_name}_pp.npz", **data_to_save)

def get_init_params(num_inputs: int, num_outputs: int, rank: int, dtype):
    return torch.randn(num_inputs, num_outputs, device=f"cuda:{rank}", dtype=dtype, requires_grad=True) // math.sqrt(num_outputs))
```

<details class="lake-collapse"><summary id="u606ea41d"><span class="ne-text">测试数据明细</span></summary><p id="u48a80cd1" class="ne-p"><span class="ne-text">x: min=-4.9706, max=4.8391</span></p><p id="u985ccd05" class="ne-p"><span class="ne-text">out: min=-5.0560, max=4.9687</span></p><p id="u4a23fc1c" class="ne-p"><span class="ne-text">ln1.weight: min=1.0000, max=1.0000</span></p><p id="u5681b963" class="ne-p"><span class="ne-text">ln1.weight_grad: min=-109.1459, max=128.9334</span></p><p id="u03fc7c2f" class="ne-p"><span class="ne-text">ln1.bias: min=0.0000, max=0.0000</span></p><p id="u3d465229" class="ne-p"><span class="ne-text">ln1.bias_grad: min=-3774.6006, max=4387.1670</span></p><p id="u27eb73d8" class="ne-p"><span class="ne-text">ln2.weight: min=1.0000, max=1.0000</span></p><p id="uc4f0fe44" class="ne-p"><span class="ne-text">ln2.weight_grad: min=-85.5414, max=59.1827</span></p><p id="u5525b1ba" class="ne-p"><span class="ne-text">ln2.bias: min=0.0000, max=0.0000</span></p><p id="u0c49fb24" class="ne-p"><span class="ne-text">ln2.bias_grad: min=-2198.4604, max=2155.7527</span></p><p id="u1b103cd0" class="ne-p"><span class="ne-text">attn.q_proj.weight: min=-0.0312, max=0.0312</span></p><p id="ud00ca6a8" class="ne-p"><span class="ne-text">attn.q_proj.weight_grad: min=-6.1076, max=6.1396</span></p><p id="u8ef1d1fb" class="ne-p"><span class="ne-text">attn.k_proj.weight: min=-0.0312, max=0.0312</span></p><p id="u7aa54daf" class="ne-p"><span class="ne-text">attn.k_proj.weight_grad: min=-5.2478, max=5.7022</span></p><p id="u07db0b0a" class="ne-p"><span class="ne-text">attn.v_proj.weight: min=-0.0312, max=0.0312</span></p><p id="u768647f9" class="ne-p"><span class="ne-text">attn.v_proj.weight_grad: min=-408.1255, max=415.7727</span></p><p id="ubf69bd48" class="ne-p"><span class="ne-text">attn.out_proj.weight: min=-0.0312, max=0.0312</span></p><p id="ufd34c160" class="ne-p"><span class="ne-text">attn.out_proj.weight_grad: min=-182.0162, max=232.7433</span></p><p id="u70694e27" class="ne-p"><span class="ne-text">ffn.fc1.weight: min=-0.0312, max=0.0312</span></p><p id="u187acb23" class="ne-p"><span class="ne-text">ffn.fc1.weight_grad: min=-207.3446, max=211.7830</span></p><p id="u1ef80f66" class="ne-p"><span class="ne-text">ffn.fc2.weight: min=-0.0156, max=0.0156</span></p><p id="u0f5836a0" class="ne-p"><span class="ne-text">ffn.fc2.weight_grad: min=381.3049, max=576.0583</span></p><p id="uf382d867" class="ne-p"><span class="ne-text">Saved bf16 inputs &amp; params to: attention_block_fp32.npz</span></p><p id="u8e806d98" class="ne-p"><span class="ne-text">Keys: ['x', 'out', 'ln1.weight', 'ln1.weight_grad', 'ln1.bias', 'ln1.bias_grad', 'ln2.weight', 'ln2.weight_grad', 'ln2.bias', 'ln2.bias_grad', 'attn.q_proj.weight', 'attn.q_proj.weight_grad', 'attn.k_proj.weight', 'attn.k_proj.weight_grad', 'attn.v_proj.weight', 'attn.v_proj.weight_grad', 'attn.out_proj.weight', 'attn.out_proj.weight_grad', 'ffn.fc1.weight', 'ffn.fc1.weight_grad', 'ffn.fc2.weight', 'ffn.fc2.weight_grad']</span></p><p id="u814e8b43" class="ne-p"><br></p><p id="uf3870a91" class="ne-p"><span class="ne-text">x: min=-4.4814, max=4.7342</span></p><p id="u19541590" class="ne-p"><span class="ne-text">out: min=-0.0003, max=0.0002</span></p><p id="u338ab78a" class="ne-p"><span class="ne-text">linears.0.weight: min=-0.0110, max=0.0110</span></p><p id="ub6ff21a0" class="ne-p"><span class="ne-text">linears.0.weight_grad: min=-9.8917, max=9.0857</span></p><p id="uad038c20" class="ne-p"><span class="ne-text">linears.1.weight: min=-0.0110, max=0.0110</span></p><p id="ud10b49c6" class="ne-p"><span class="ne-text">linears.1.weight_grad: min=-12.7439, max=15.4155</span></p><p id="u7bdb02fc" class="ne-p"><span class="ne-text">linears.2.weight: min=-0.0110, max=0.0110</span></p><p id="ub7c3be6d" class="ne-p"><span class="ne-text">linears.2.weight_grad: min=-18.5076, max=20.3607</span></p><p id="u6f7b4759" class="ne-p"><span class="ne-text">linears.3.weight: min=-0.0110, max=0.0110</span></p><p id="u43a71830" class="ne-p"><span class="ne-text">linears.3.weight_grad: min=-20.1172, max=21.0355</span></p><p id="uc9b6671f" class="ne-p"><span class="ne-text">linears.4.weight: min=-0.0110, max=0.0110</span></p><p id="u13f3b111" class="ne-p"><span class="ne-text">linears.4.weight_grad: min=-22.4746, max=22.7017</span></p><p id="u03d2ea76" class="ne-p"><span class="ne-text">linears.5.weight: min=-0.0110, max=0.0110</span></p><p id="ua50c9ae0" class="ne-p"><span class="ne-text">linears.5.weight_grad: min=-20.6176, max=23.5759</span></p><p id="u4ae65ddf" class="ne-p"><span class="ne-text">linears.6.weight: min=-0.0110, max=0.0110</span></p><p id="u9335a5ab" class="ne-p"><span class="ne-text">linears.6.weight_grad: min=-20.3372, max=19.9608</span></p><p id="u53de1571" class="ne-p"><span class="ne-text">linears.7.weight: min=-0.0110, max=0.0110</span></p><p id="u0bca333c" class="ne-p"><span class="ne-text">linears.7.weight_grad: min=-5.1309, max=5.3119</span></p><p id="u7e0382f1" class="ne-p"><span class="ne-text">Saved bf16 inputs &amp; params to: mlp_fp32.npz</span></p><p id="u3d6cc85b" class="ne-p"><span class="ne-text">Keys: ['x', 'out', 'linears.0.weight', 'linears.0.weight_grad', 'linears.1.weight', 'linears.1.weight_grad', 'linears.2.weight', 'linears.2.weight_grad', 'linears.3.weight', 'linears.3.weight_grad', 'linears.4.weight', 'linears.4.weight_grad', 'linears.5.weight', 'linears.5.weight_grad', 'linears.6.weight', 'linears.6.weight_grad', 'linears.7.weight', 'linears.7.weight_grad']</span></p></details>