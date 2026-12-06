# EAGLE-3 配置与运行指南

本文档整理项目使用的 Llama-3.1-8B-Instruct + EAGLE-3 配置，供新环境搭建和实验复现使用。配置来源包括 `vllm_eagle3安装local.ipynb`、项目脚本和已有 benchmark 记录。凡原始材料未记录的信息均明确标出，不作为已验证环境参数。

## 1. 实验配置摘要

| 项目 | 已记录配置 |
|---|---|
| Target 模型 | `LLM-Research/Meta-Llama-3.1-8B-Instruct`（ModelScope）；本地目录示例 `/root/autodl-tmp/models/LLM-Research--Meta-Llama-3.1-8B-Instruct/snapshots/master` |
| EAGLE-3 Draft | `RedHatAI/Llama-3.1-8B-Instruct-speculator.eagle3`；本地目录示例 `/root/autodl-tmp/models/Llama-3.1-8B-Instruct-eagle3` |
| 推理引擎 | vLLM 0.27.1（项目 hook 和实验记录按此版本） |
| Python | 3.10+；虚拟环境路径 `/root/autodl-tmp/venv` |
| Tensor parallel | Target TP=1，Draft TP=1 |
| 最大上下文 | 4096 tokens |
| 最大并发序列 | 16（C=16 主实验） |
| GPU 显存占用参数 | 0.85（主 benchmark 配置） |
| EAGLE 方法 | `eagle3`，常用 k=3；另有 k=2 对照 |
| 服务端口 / 服务名 | 8000 / `llama-3.1-8b` |
| Benchmark | 160 prompts；HumanEval 为 164；`/v1/completions`；`--skip-chat-template` |

原始 notebook 也出现过 `gpu-memory-utilization=0.95`、上下文 8192 或未设 `max-num-seqs` 的启动命令。这些属于不同的试运行片段，本项目主对照采用表中 4096、16、0.85 的配置。复现实验时请不要混用配置。

## 配置与实验流程

```mermaid
flowchart LR
    A[创建 Python 环境] --> B[下载 Target 模型]
    B --> C[下载 EAGLE-3 Draft]
    C --> D[启动 vLLM 服务]
    D --> E[运行 vLLM benchmark]
    D --> F[可选：安装 observe hook]
    F --> G[C=1 采集逐步接受日志]
    G --> H[转换为 steps.jsonl]
    H --> I[离线回放策略并标注为估算]
```

## 2. 创建运行环境

原始 notebook 使用以下方式创建环境：

```bash
python -m venv /root/autodl-tmp/venv
source /root/autodl-tmp/venv/bin/activate
python -m pip install --upgrade pip
pip install vllm transformers
```

**复现提示：** 上述安装命令没有锁定依赖版本；不同日期执行可能安装到不同版本。项目实验记录使用 vLLM 0.27.1。正式复现时应使用对应版本，并保存 `python --version`、`pip freeze`、PyTorch/CUDA 版本及 GPU 型号。现有 notebook 没有记录完整的 GPU、驱动和 CUDA 信息，因此这些仍是复现信息缺口。

检查环境：

```bash
python -c 'import vllm; print(vllm.__version__)'
python -c 'import torch; print(torch.cuda.is_available(), torch.version.cuda)'
```

## 3. 下载模型

Target 模型在 notebook 中通过 ModelScope 下载：

```bash
pip install modelscope
python - <<'PY'
from modelscope import snapshot_download
path = snapshot_download(
    "LLM-Research/Meta-Llama-3.1-8B-Instruct",
    cache_dir="/root/autodl-tmp",
)
print(path)
PY
```

Draft 模型使用 notebook 指定的 Hugging Face 仓库：

```bash
export HF_ENDPOINT=https://hf-mirror.com
hf download RedHatAI/Llama-3.1-8B-Instruct-speculator.eagle3 \
  --local-dir /root/autodl-tmp/models/Llama-3.1-8B-Instruct-eagle3
```

请确认本地模型目录实际存在，并在实验记录中保存模型仓库、revision/commit 或权重文件校验信息。仓库路径示例不保证与每台机器的缓存布局一致。

## 4. 启动服务

项目提供 `serve_k.sh`，参数 k=0 表示关闭投机解码，k=2/3 表示 EAGLE-3 draft token 数：

```bash
./serve_k.sh 3
```

等价的主实验启动参数如下：

```bash
vllm serve "$MODEL" \
  --served-model-name llama-3.1-8b \
  --tensor-parallel-size 1 \
  --max-model-len 4096 \
  --max-num-seqs 16 \
  --port 8000 \
  --gpu-memory-utilization 0.85 \
  --speculative-config '{"method":"eagle3","model":"/root/autodl-tmp/models/Llama-3.1-8B-Instruct-eagle3","num_speculative_tokens":3,"draft_tensor_parallel_size":1}'
```

如果模型路径不同，可覆盖环境变量：

```bash
MODEL=/path/to/target DRAFT=/path/to/eagle3 ./serve_k.sh 3
```

vLLM 0.27.1 的主配置不要添加 `stats_reporting_level`。项目的逐步 observe hook 由 `install_observe_hook.py` 单独安装，安装前应确认 vLLM 版本并保留原文件备份；升级 vLLM 后需重新核对 hook。

## 5. 运行 benchmark

确认服务已启动后，在另一个终端执行：

```bash
DATASET=mtbench K=3 T=0 C=16 ./run_bench.sh
```

项目支持 `mtbench`、`humaneval`、`gsm8k`、`alpaca`。例如比较无投机基线与 EAGLE-3：

```bash
DATASET=mtbench K=0 T=0 C=16 ./run_bench.sh
DATASET=mtbench K=3 T=0 C=16 ./run_bench.sh
```

脚本调用 `vllm bench serve`，使用 `/v1/completions`、`--skip-chat-template`、保存 summary 和 detailed 输出。结果默认写入 `/root/autodl-tmp/datasets/week1_results/`，可通过 `RESULT_DIR` 覆盖。运行前应保证数据集 JSONL 与脚本中的 `DATA_PATH` 一致。

## 6. 采集逐步接受记录与离线回放

需要 C=1 逐步日志时，先按项目说明安装 observe hook，再用 k=3、C=1 运行 `run_c1_replay.sh <dataset>`。该流程采集固定策略轨迹，转换成 `steps.jsonl` 并运行离线分析。

离线回放会重用采集策略下的后续接受长度，因此属于固定轨迹估算，不能替代真实在线自适应策略 benchmark。并发大于 1 时当前转换器不能得到干净逐请求逐步日志；不要将跳过 batch 行后的日志当作完整并发轨迹。

## 7. 每次实验建议归档

为保证别人能复现并核对结果，每次运行至少保存：

- 日期、主机/GPU 型号与数量、显存；驱动、CUDA、PyTorch、Python、vLLM 版本；
- Target/Draft 模型的仓库与 revision；完整服务端命令和 benchmark 命令；
- 数据集版本、请求数、temperature、k、最大并发、预热方式和运行顺序；
- 原始 benchmark JSON、detailed 请求结果、observe JSONL、转换后的 steps JSONL；
- 若安装 hook，保存补丁差异、原文件备份信息和卸载方式。

建议至少重复运行并交替配置顺序。当前随附的历史数字大多是单次记录，报告中应保留这一限制。
