# 服务器试点运行步骤（InfoZoom）

更新于 2026-12-20，对应 `main` 上的提交 "feat: port to the released qwen4_moe checkpoint"。

试点用真实的 Qwen4-35B-A3B 把整条流水线各跑一小段：

> 数据转换 → ΔSI → SFT 冷启动 → vLLM 采样 → GRPO → router 蒸馏 → 评测 → Pareto

试点有三个目的：

1. 确认每一步在真实权重上能跑通、产物有效；本地只在随机小模型上测过。
2. 定下后续所有运行共用的参数：`--max-memory-gpu`、`--min-scale`，以及 vLLM 能否承担采样。
3. 记录每一步的耗时和显存，用来估算全量运行。

试点结果**不用于分析**，也不做方法选择。全部通过后，再按 [ZOOM_TRAINING.md](ZOOM_TRAINING.md) 和 [ROUTER_DISTILL.md](ROUTER_DISTILL.md) 跑全量。

## 机器分工

| 机器 | 本试点里跑什么 |
| --- | --- |
| 4×L20（下称 L20） | 所有 HF 任务：探测、ΔSI、SFT、GRPO 训练端、router、评测 |
| 4×4090（下称 4090） | 第 6 步起的 `vllm serve`（GRPO 采样端） |

两台机器不能合进一个 `device_map` 或一个进程。下文主机名 `gpu4090` 换成 4090 的实际地址。

---

## 0. 准备（只做一次）

### 0.1 代码与环境（L20）

```bash
cd /home/nas/lsr
git clone https://github.com/inorganicwriter/InfoZoom.git   # 已有就 cd InfoZoom && git pull
cd InfoZoom
git log --oneline | grep 'port to the released qwen4_moe'     # 必须有输出
pip install -e ".[analysis,dev,qwen4]"
python -c "import transformers; print(transformers.__version__)"
python -m pytest -q                                           # 约 1 分钟，应全部通过
```

- 需要 Python ≥ 3.11 和 transformers ≥ 5.27.1，更早的版本不认识 `qwen4_moe`。
- 测试应没有因缺少 `transformers.models.qwen4_moe` 而跳过的项目。
- 权重自带处理器和分词器代码，InfoZoom 只对这部分打开 `trust_remote_code`。运行前先看一遍模型目录里的 `*.py`。
- 建议给 InfoZoom 单独建一个环境，不和 GLARE 或 vLLM 的环境混用，免得升级一边破坏另一边。

### 0.2 公共变量

下文每个 shell 都先执行这一段：

```bash
cd /home/nas/lsr/InfoZoom
export QWEN4_PATH=/home/nas/lsr/huggingface/Qwen/Qwen4-35B-A3B
export CUDA_VISIBLE_DEVICES=0,1,2,3
export USE_HUB_KERNELS=0                          # 不让 transformers 在运行时下载未固定版本的加速代码
MODEL="--model $QWEN4_PATH --model-key qwen4 --max-memory-gpu 40GiB --ple-offload"
P=/home/nas/lsr/InfoZoom/data/experiments/pilot   # 绝对路径：LoRA 路径要原样发给 4090 上的 vLLM
mkdir -p $P logs
```

`--ple-offload` 对这个权重是必需的：约 41 GB 的 PLE 表留在主机内存，其余约 71 GB 放在 GPU 上。漏掉它，大部分层可能被挤到 CPU。L20 需要至少 41 GB 空闲内存。

### 0.3 数据链接

IMAGEO 和 im2gps3k 复用 GLARE 的数据。im2gps3k 是留出测试集，训练命令会拒绝其中的图片；缺这个文件时训练命令直接报错。

```bash
mkdir -p data
ln -s /home/nas/lsr/GLARE/data/imageo   data/imageo
ln -s /home/nas/lsr/GLARE/data/im2gps3k data/im2gps3k
ls data/im2gps3k/ground_truth.csv        # 必须存在
```

基准和 Visual-CoT 的下载位置见 [BENCHMARKS.md](BENCHMARKS.md) 和 [TRAINING_DATA.md](TRAINING_DATA.md)。试点最少需要：

- V\*Bench；
- Visual-CoT 的 metadata，以及 `textvqa`、`docvqa`、`infographicsvqa` 三个图片目录。

HR-Bench 和 InfographicVQA 已下载的话一并转换，没下载就先跳过。

### 0.4 显存记录

每一步运行前，在另一个 shell 里开始记录，结束后按 Ctrl-C：

```bash
nvidia-smi --query-gpu=timestamp,index,memory.used --format=csv -l 5 > logs/gpu_<步骤名>.csv
```

每一步的耗时用 `time` 记录，填进第 11 节的表。

---

## 1. 首次检查（L20）

### 1.1 架构探测

不读权重，不占显存。

```bash
python scripts/probe_model_architecture.py --model-key qwen4 --model "$QWEN4_PATH" --instantiate \
  --output data/experiments/probes/qwen4_architecture.json
```

GLARE 试点 0.2b 节跑的是同一个探测，跑过就把结果复制过来。对照下表，不符时先停下告知代码维护者：

| 项目 | 要求 |
| --- | --- |
| `model_type` | `qwen4_moe` |
| 层分布 | 30 层 `linear_attention`，10 层 `indexed_attention`（3、7、…、39） |
| `indexer_budget` / `indexer_compress_ratio` | 2048 / 4 |
| `bf16_gb_on_gpu` / `bf16_gb_ple_tables_in_ram` | 约 71 / 41 |
| 处理器各项的 `within_image_budget` | `true` |

---

## 2. 数据转换（L20，只用 CPU）

### 2.1 基准

```bash
python -m infozoom bench-convert vstar --root data/vstar_bench --output data/tasks/vstar.jsonl
# 已下载才跑：
python -m infozoom bench-convert hrbench --root data/hr_bench/hr_bench_4k.tsv \
  --image-dir data/tasks/hrbench_4k_images --output data/tasks/hrbench_4k.jsonl
python -m infozoom bench-convert hrbench --root data/hr_bench/hr_bench_8k.tsv \
  --image-dir data/tasks/hrbench_8k_images --output data/tasks/hrbench_8k.jsonl
python -m infozoom bench-convert infovqa --root data/infovqa/infographicsVQA_val_v1.0_withQT.json \
  --image-dir data/infovqa/images --output data/tasks/infovqa_val.jsonl
```

记下每个文件打印的 `samples`，预期值如下：

| 文件 | 预期 |
| --- | --- |
| V\*Bench | 191 |
| HR-Bench 4K / 8K | 各 800 |
| InfographicVQA val | 约 2,801 |

数目对不上，先查清原因再继续。

### 2.2 IMAGEO 训练集

```bash
python -m infozoom train-convert geo --root data/imageo/ground_truth.csv \
  --image-dir data/imageo/images --manifest data/imageo/sample_manifest.csv \
  --output data/train/imageo.jsonl
```

### 2.3 Visual-CoT

第一遍不加任何过滤，只看各项计数：

```bash
python -m infozoom train-convert viscot --root data/viscot/metadata --image-dir data/viscot/cot \
  --datasets textvqa docvqa infographicsvqa --output $P/viscot_unfiltered.jsonl \
  | tee logs/viscot_unfiltered.json
```

- `no_image` 必须为 0。不为 0，说明图片目录和 Visual-CoT README 写的不一致，先修目录。
- `scale_0-1`、`scale_1-2`……给出各图相对图像预算的大小分布。据此选 `--min-scale`：留下来的图要多于 1,000 张，且最好以大于等于 2 倍预算的图为主。

第二遍加过滤。`--exclude` 列出 2.1 生成的全部基准文件，`<S>` 换成上面选定的值：

```bash
python -m infozoom train-convert viscot --root data/viscot/metadata --image-dir data/viscot/cot \
  --datasets textvqa docvqa infographicsvqa --max-box-area 0.1 --per-dataset 2000 --min-scale <S> \
  --exclude data/tasks/*.jsonl --near-duplicate --output data/train/viscot.jsonl \
  | tee logs/viscot.json
```

把 `benchmark_image`、`benchmark_near_duplicate`、`small_image` 和最终的 `samples` 记下来。

### 2.4 划分

```bash
python -m infozoom split --samples data/train/imageo.jsonl data/train/viscot.jsonl \
  --output-dir $P/split
```

`split_report.json` 里的 `sample_cluster_overlap` 必须为 0。

---

## 3. 线索框（GLARE 仓库）

ΔSI 的 clue 候选来自 Qwen4 自己报告的线索框，由 GLARE 试点第 5b.1 节导出。这里把文件复制过来：

```bash
G=/home/nas/lsr/GLARE/data/experiments/imageo/qwen4/pilot_limit20
[ -f $G/clue_boxes_qwen4.jsonl ] || (cd /home/nas/lsr/GLARE && python scripts/export_clue_boxes.py \
  --pred $G/results_qwen4.json --gt data/imageo/ground_truth.csv --output $G/clue_boxes_qwen4.jsonl)
cp $G/clue_boxes_qwen4.jsonl $P/
python -c "import json,sys; [print(json.loads(l)['image_id']) for l in open(sys.argv[1], encoding='utf-8')]" \
  $P/clue_boxes_qwen4.jsonl > $P/clue_ids.txt
wc -l $P/clue_ids.txt
```

GLARE 的 Qwen4 试点还没跑（`$G/results_qwen4.json` 不存在，例如 Qwen4 的推理服务还没部署好）时，跳过本节。4.1 去掉 `--clues`，改用 `--ids $P/split/train_ids.csv --limit 20`，这样只评网格候选。

---

## 4. ΔSI（L20）

### 4.1 IMAGEO，带线索框

```bash
time python -m infozoom info-gain --samples data/train/imageo.jsonl $MODEL \
  --clues $P/clue_boxes_qwen4.jsonl --ids $P/clue_ids.txt \
  --generate --steps 2 --entropy-candidates 20 \
  --output $P/info_gain_imageo 2>&1 | tee logs/info_gain_imageo.log
```

### 4.2 Visual-CoT，带白盒注意力框

```bash
time python -m infozoom info-gain --samples data/train/viscot.jsonl $MODEL \
  --ids $P/split/train_ids.csv --limit 20 --attention-boxes \
  --generate --steps 2 --output $P/info_gain_viscot 2>&1 | tee logs/info_gain_viscot.log
```

### 4.3 检查

```bash
for d in imageo viscot; do
  python -c "import json,sys; r=[json.loads(l) for l in open(sys.argv[1], encoding='utf-8')]; \
print(sys.argv[1], len(r), 'valid', sum(x['valid'] for x in r))" $P/info_gain_$d/info_gain.jsonl
  python scripts/analyze_info_gain.py --results $P/info_gain_$d/info_gain.jsonl \
    --output $P/info_gain_$d/summary.json
done
grep -h '"ple_offloaded_bytes"' $P/info_gain_*/run_manifest.json
```

- **通过标准：** 每张图都有一行，`valid` 至少占 90%；manifest 里 `ple_offloaded_bytes` 约为 4.1e10。
- **无效行：** 看它的 `errors` 字段。
- **门槛：** 20 张图不足以判断三道门槛，只确认 `summary.json` 能生成。
- **耗时：** 记下每张图的平均耗时。

---

## 5. SFT 冷启动（L20）

```bash
python -m infozoom build-sft --samples data/train/imageo.jsonl data/train/viscot.jsonl \
  --info-gain $P/info_gain_imageo/info_gain.jsonl $P/info_gain_viscot/info_gain.jsonl \
  --train-ids $P/split/train_ids.csv --output $P/sft_rows.jsonl
wc -l $P/sft_rows.jsonl

time python -m infozoom sft --samples data/train/imageo.jsonl data/train/viscot.jsonl $MODEL \
  --data $P/sft_rows.jsonl --output $P/sft --epochs 1 --grad-accum 4 2>&1 | tee logs/sft.log
```

通过标准：

- `sft_rows.jsonl` 不为空。4.1 的图片有一部分会落在验证集里，会被丢掉，这属于正常。
- `rows` 为 0 时先看计数，只有两种跳过：
  - `skip_uninformative`：没有一个裁剪的 ΔSI 达到 `--gain-threshold`，原图也答错了；
  - `skip_zoom_not_helpful`：放大后仍然答错。

  这两种跳过本身就是试点要记录的信息。为了让后续步骤能测下去，改用框监督的样本：

  ```bash
  python -m infozoom build-sft --samples data/train/viscot.jsonl --from-boxes \
    --train-ids $P/split/train_ids.csv --output $P/sft_rows.jsonl
  ```

  然后照常跑 `sft`。
- `sft_log.jsonl` 里的 loss 是有限值。
- 生成了 `$P/sft/final/`。

记下峰值显存。

---

## 6. vLLM 采样端

### 6.1 启动（4090）

```bash
export VLLM_ALLOW_RUNTIME_LORA_UPDATING=True
vllm serve "$QWEN4_PATH" --served-model-name qwen4 --trust-remote-code \
  --hf-overrides '{"model_type": "qwen4_exp", "architectures": ["Qwen4ExpForConditionalGeneration"]}' \
  --chat-template "$QWEN4_PATH/tokenizer-compat/chat_template.jinja" \
  --tensor-parallel-size 4 --dtype bfloat16 \
  --enable-lora --max-lora-rank 16 --max-loras 2 \
  --limit-mm-per-prompt '{"image": 4}' --max-model-len 16384 \
  --generation-config vllm --gpu-memory-utilization 0.92 \
  --host 0.0.0.0 --port 8000 2>&1 | tee logs/vllm_infozoom_pilot.log
```

- 各参数的含义见 [SERVER.md](SERVER.md) 第 1 节。
- KV cache 不够时改用 `--quantization fp8`。
- NCCL 启动时卡住，就设置 `NCCL_P2P_DISABLE=1`。
- vLLM 0.35.0 要求 Python ≥ 3.11，现有的 `vllm_env`（3.10）不能用，需要新建环境；4090 主机还要有 41 GB 空闲内存放 PLE 表。
- vLLM 0.35.0 没有注册 `qwen4_moe`，`--hf-overrides` 让它按结构相同的 `qwen4_exp` 加载。这只在源码上核对过，没有在真实权重上跑过。
- `--chat-template` 不能省：权重根目录没有 Jinja 模板，不给模板时 vLLM 会拒绝所有聊天请求。不要把模板复制到模型根目录，否则训练端的处理器会报错。
- 加载失败时把日志发给代码维护者，第 8.1 步改用 HF 采样，其余步骤照常。

### 6.2 探测（L20）

```bash
python -m infozoom vllm-probe --vllm-url http://gpu4090:8000 \
  --model "$QWEN4_PATH" --model-key qwen4 \
  --lora $P/sft/final --compare-logprobs 2>&1 | tee logs/vllm_probe.json
```

退出码为 0 才算通过，各检查项的含义见 SERVER.md。`lora_hot_load` 失败有两种情况：

- **4090 看不到这个 LoRA 目录：** 通常是因为两台机器没有共同挂载 `/home/nas`。先把目录同步过去，再重跑探测。
- **只是不支持 linear attention 上的 LoRA：** 按 SERVER.md 换 `--lora-targets`，重跑第 5 步和本步。

把 `logprob_gap` 的均值和最大值记入第 11 节。

---

## 7. Router 蒸馏与压缩评测（L20）

```bash
time python -m infozoom router-distill --samples data/train/imageo.jsonl data/train/viscot.jsonl $MODEL \
  --info-gain $P/info_gain_imageo/info_gain.jsonl $P/info_gain_viscot/info_gain.jsonl \
  --train-ids $P/split/train_ids.csv --epochs 1 \
  --feature-cache $P/router_features --output $P/router 2>&1 | tee logs/router_distill.log

time python -m infozoom router-eval --samples data/tasks/vstar.jsonl $MODEL --limit 20 \
  --router $P/router/router.pt \
  --modes full router random fastv visionzip qsa lowres --keep-ratios 0.5 \
  --output $P/router_eval 2>&1 | tee logs/router_eval.log
```

通过标准：

- 生成了 `router.pt`。
- `router_eval/summary.json` 里每种模式都有结果。
- 各压缩模式（`lowres` 除外）的提示 token 数比 `full` 少。只有照片的 token 会被压缩，文本不压缩，所以减少的量约为照片 token 数（图像预算 560 个）的一半，而不是整个提示的一半。

`fastv` 会临时切换到 eager attention，显存比其他模式高，记下峰值。

---

## 8. GRPO（L20 训练，4090 采样）

### 8.1 vLLM 采样

```bash
time python -m infozoom grpo --samples data/train/imageo.jsonl data/train/viscot.jsonl $MODEL \
  --train-ids $P/split/train_ids.csv --init-lora $P/sft/final --output $P/grpo_vllm \
  --rollout-engine vllm --vllm-url http://gpu4090:8000 --vllm-sync-dir $P/lora_sync \
  --steps 3 --images-per-step 2 --group-size 4 --save-every 3 2>&1 | tee logs/grpo_vllm.log
```

- 两台机器不共享 `/home/nas` 时，加上 `--vllm-sync-command 'rsync -a {local}/ gpu4090:{remote}/'` 和 `--vllm-remote-dir <4090 上的目录>`。
- 6.1 没能启动 vLLM 时，把 `--rollout-engine vllm` 及其后的 vLLM 参数换成 `--rollout-engine hf`。

检查 `train_log.jsonl` 的每一行：

| 字段 | 通过标准 |
| --- | --- |
| `prompt_mismatch` | 0，不为 0 就停下，重跑 6.2 |
| `tis_mean` | 接近 1 |
| `rollout_logp_gap` | 与 6.2 的 `logprob_gap` 同一量级 |
| `reward_mean`、`loss` | 有限值 |
| `seconds` | 每步总耗时，记入第 11 节 |

还要确认生成了 `$P/grpo_vllm/final/`。

### 8.2 合并 token 的 GRPO（HF 采样）

合并 token 的前向 vLLM 跑不了，这条路径只能用 HF：

```bash
time python -m infozoom grpo --samples data/train/imageo.jsonl data/train/viscot.jsonl $MODEL \
  --train-ids $P/split/train_ids.csv --init-lora $P/sft/final --output $P/grpo_merged \
  --merge-mode router --router $P/router/router.pt --keep-ratio 0.5 \
  --steps 1 --images-per-step 1 --group-size 4 --save-every 1 2>&1 | tee logs/grpo_merged.log
```

通过标准与 8.1 相同（`prompt_mismatch` 只在 vLLM 采样时出现）。记下单步耗时，和 8.1 每个 episode 的平均耗时做比较。

---

## 9. 评测（L20）

全部在 V\*Bench 前 20 题上跑：

```bash
E="--samples data/tasks/vstar.jsonl --limit 20"
python -m infozoom eval $E $MODEL --output $P/eval_base
python -m infozoom eval $E $MODEL --lora $P/grpo_vllm/final --gate-record --score-gains --output $P/eval_grpo
python -m infozoom eval $E $MODEL --lora $P/grpo_merged/final --merge-mode router \
  --router $P/router/router.pt --keep-ratio 0.5 --gate-record --score-gains --output $P/eval_merged
python -m infozoom eval $E $MODEL --baseline random --output $P/eval_random
python -m infozoom eval $E $MODEL --baseline search --output $P/eval_search

python -m infozoom pareto --output $P/pareto \
  --run base=$P/eval_base grpo=$P/eval_grpo merged=$P/eval_merged \
        random=$P/eval_random search=$P/eval_search compress=$P/router_eval
```

通过标准：

- 每个目录都有 `summary.json`。
- `invalid_rate` 低于 0.2。冷启动只训练了几十条，偏高也可以接受，但要记下来。
- `pareto/pareto.csv` 能生成，并且 `same_images` 为真。

精度**不做解读**。

---

## 10. GLARE 衔接

第 4 步的 `info_gain_imageo/info_gain.jsonl` 由 GLARE 读取，做线索充分性分析。命令和检查项见 GLARE 试点手册第 5b.2 节，在 GLARE 仓库里运行。

---

## 11. 记录表

试点结束后填写，发给代码维护者：

| 项目 | 记录 |
| --- | --- |
| transformers / vLLM 版本 | |
| `model_type`；线性/稀疏层数；`indexer_budget` | |
| `ple_offloaded_bytes`；主机内存峰值 | |
| 基准条数（V\*、HR 4K/8K、InfoVQA） | |
| Visual-CoT：`scale_*` 分布；选定 `--min-scale`；`benchmark_near_duplicate` | |
| info-gain：每图耗时；`valid` 比例；峰值显存 | |
| SFT：每条耗时；峰值显存 | |
| vllm-probe：各项通过情况；`logprob_gap` | |
| GRPO vLLM：每步耗时；`tis_mean`；`prompt_mismatch` | |
| GRPO merged（HF）：每步耗时 | |
| router-distill / router-eval：耗时；fastv 峰值显存 | |
| eval：每题耗时；`invalid_rate` | |

**全量耗时估算：** 每图耗时 × 全量图数。例如 info-gain 在 IMAGEO 和 Visual-CoT 训练集上全跑一遍的时间。估算结果决定全量运行要不要分片。

## 12. 收尾

- 停掉 4090 上的 vLLM。
- `$P` 只用于试点，全量运行用新的目录，不要在试点目录上续跑。
- `logs/` 和 `data/experiments/probes/` 保留。
