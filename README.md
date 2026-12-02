# Semi-supervised image–text retrieval

在只开放部分训练图英文描述的条件下，未配对训练图能给双向检索带来多少额外收益？这里发布研究代码、评估协议和写作说明。图像、标注、逐图配文、区域框、特征、模型实现与权重均不随仓库分发。

**起稿入口：** [论文各节、算法和证据的对应关系](docs/manuscript.md)。**运行入口：** [环境、私有输入与命令](docs/reproduction.md)。

| 阶段 | 代码 | 输出或对照 |
|---|---|---|
| 选择标注预算 | [视觉覆盖核心](agriculture/select_anchors.py)、[近邻对比图](agriculture/select_contrast.py) | 只读训练图像特征；先锁定图号再开放 L 的原文 |
| 给未配对图配文 | [英文事实抽取](agriculture/surface_facts.py)、[候选迁移](agriculture/mine_candidates.py)、[组合描述](agriculture/assemble.py)、[第二批质量选择](agriculture/select_quality.py) | 保留供体、原文片段和目标图证据；证据不足时不强行配对 |
| 农业主训练 | [监督与伪配对双向损失](agriculture/train.py)、[多正例与前缀](agriculture/prefixes.py)、[原配检索评估](agriculture/evaluate.py) | 相同 L 排程下比较仅监督与 L＋U；冻结 FG-CLIP 2 骨干 |
| 公开集 | [自动短语组装](bench/suite/assemble.py)、[六组同预算对照](bench/suite/fit_suite.py) | RSITMD、RSICD、Flickr30K；双向 R@1/5/10、MRR |
| 扩展实验 | [区域损失与部分解冻](regional/fit.py)、[原段落内的分句](regional/literal.py)、[同图交换框诊断](agri_retrieval/probe.py) | 分离局部目标、解冻和候选框位置的作用 |

农业完整配文中含有看图复核和补写。自动提名与组句代码可以复算相应批次，不能仅凭代码还原未发布的人工或视觉审阅决定。公开集实验使用独立的自动版本。局部训练属于后续验证，并非历史农业主结果的训练目标。
