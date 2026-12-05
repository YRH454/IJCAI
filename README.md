# Semi-supervised image–text retrieval

在只开放部分训练图英文描述的条件下，未配对训练图能给双向检索带来多少额外收益？这里发布研究代码、评估协议和写作说明。数据、逐图配文、区域框、缓存和模型权重不随仓库分发。

**模型源码：** [SigLIP 2 检索学生与训练目标](agri_retrieval/model.py) · [供体及目标区域证据接口](agri_retrieval/evidence.py) · [离线匹配](agri_retrieval/scene_set_map.py)与[独立核查](agri_retrieval/scene_set_verify.py) · [可选的原文片段扩展](agri_retrieval/scene_length_match.py)。

公开集模型让整图和裁片共享视觉塔，整句和短语共享文本塔。配对验证先离线完成。训练目标由有标注的整图配文、U 整图与事实集合、U 裁片与原文短语三项组成。这里提供的是已经使用的视觉 FFN 与池化头配置。农业历史主实验仍是下表的整图方案。

安装 [requirements.txt](requirements.txt) 中的依赖后，运行 `python -m unittest discover -s tests -v` 即可用随机初始化的小模型检查接口，无需实验数据或预训练权重。[只读前向示例](agri_retrieval/framework_example.py)（`python -m agri_retrieval.framework_example --help`）说明如何使用本地模型和已有的合格配对。完整离线建库还需本地 spaCy 英语模型 en_core_web_sm，区域提议与核查依赖相应的本地预训练模型；历史训练入口使用私有清单与缓存。[训练种子入口](agri_retrieval/seed_repeats.py)保留三个新增种子 202612014、202612015、202612016。

**新增实验：** [证据约束的双向匹配与训练代码](docs/reciprocal-evidence.md)。局部证据可以单独监督图像区域；整图只接收覆盖完整的组装配文。

**RCSL 融合实验与作图入口：** [整体流程图、候选重排、证据路由、并联辅助梯度](docs/rcsl-evidence.md)。候选重排改伪配对选择；证据路由保留伪配对并重分配整句／区域训练权重。两条分支分别评估。可用 `python -m agri_retrieval.rcsl_example routed` 检查前向和反向接口。

**起稿入口：** [论文各节、算法和证据的对应关系](docs/manuscript.md)。**运行入口：** [环境、私有输入与命令](docs/reproduction.md)。

| 阶段 | 代码 | 输出或对照 |
|---|---|---|
| 选择标注预算 | [视觉覆盖核心](agriculture/select_anchors.py)、[近邻对比图](agriculture/select_contrast.py) | 只读训练图像特征；先锁定图号再开放 L 的原文 |
| 给未配对图配文 | [英文事实抽取](agriculture/surface_facts.py)、[候选迁移](agriculture/mine_candidates.py)、[组合描述](agriculture/assemble.py)、[第二批质量选择](agriculture/select_quality.py) | 保留供体、原文片段和目标图证据；证据不足时不强行配对 |
| 农业主训练 | [监督与伪配对双向损失](agriculture/train.py)、[多正例与前缀](agriculture/prefixes.py)、[原配检索评估](agriculture/evaluate.py) | 相同 L 排程下比较仅监督与 L＋U；冻结 FG-CLIP 2 骨干 |
| 公开集 | [自动短语组装](bench/suite/assemble.py)、[六组同预算对照](bench/suite/fit_suite.py) | RSITMD、RSICD、Flickr30K；双向 R@1/5/10、MRR |
| 扩展实验 | [区域损失与部分解冻](regional/fit.py)、[原段落内的分句](regional/literal.py)、[同图交换框诊断](agri_retrieval/probe.py) | 分离局部目标、解冻和候选框位置的作用 |

农业完整配文中含有看图复核和补写。自动提名与组句代码可以复算相应批次，不能仅凭代码还原未发布的人工或视觉审阅决定。公开集实验使用独立的自动版本。局部训练属于后续验证，并非历史农业主结果的训练目标。

## 主干与训练规模

公开集与农业集共用同一视觉主干 **SigLIP 2**（SoViT-400m/14）。仅更新最后一个视觉块、注意力池化头与温度参数，共 **15.4 M**，占 394 M 总参数的 **3.9%**。逐项核对：

```
python -m bench.count_params --expected          # 打印论文报告值
python -m bench.count_params --checkpoint <DIR>  # 加载 checkpoint 实测
```

**冻结的 FG-CLIP 2 只出现在离线证据审核链路**（`scene_set_verify.py`、`rcsl_claim_bank.py`、`select_contrast.py`），不参与训练与推理；检索开销与普通双塔模型相同。

## 关键超参数

| 项目 | 取值 | 对应代码 |
|---|---|---|
| 互惠门控分位数 τ | 0.70 | `agri_retrieval/reciprocal_evidence.py` (`min_percentile`) |
| 整图集损失权重 λ_set | 0.15 | `agri_retrieval/model.py` (`set_weight`) |
| 局部裁片损失权重 λ_region | 0.10 | `agri_retrieval/model.py` (`region_weight`) |
| 推理融合权重 | 0.8·g + 0.2·ℓ | `agri_retrieval/model.py` (`retrieval_scores`) |

主表（Table 1 / Table 2）全部使用**全局打分** g(q,I)；式 (7) 的局部–全局融合仅在消融表中作为可选项比较。

## 对照方法

`bench/external_baselines.py` 登记了表 1 与表 2 中每个方法的会场、复现入口与同预算重训配置：

```
python -m bench.external_baselines
```

同仓库内实现的有 L-only、Caption-only OT、In-batch Hard/Soft-PL、RCSL 与本方法；其余方法按登记表中的条目用各自官方代码在共享主干上重训。
