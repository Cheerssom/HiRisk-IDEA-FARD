# 面向高风险跨领域决策的「可解释 + 可数学干预」LLM 框架调研与研究方案

> **目标期刊**：*Frontiers in Artificial Intelligence*（建议主投 **Machine Learning** 或 **Logic and Reasoning in AI** 板块）  
> **核心定位**：基于 **IDEA (ACL 2026 Findings)** 提出统一的高风险跨领域（**医疗 + 金融 + 司法**）可解释与可数学干预决策框架（暂定名 **`HiRisk-IDEA`**）。

---

## 一、`IDEA (ACL 2026)` 源码现状核查与核心算法拆解

### 1.1 GitHub 仓库核查结论（重要发现）

经核查论文官方仓库 `https://github.com/leonbig/IDEA`（*IDEA: An Interpretable and Editable Decision-Making Framework for LLMs via Verbal-to-Numeric Calibration*，ACL 2026 Findings）：
* **当前状态**：仓库目前仅包含一个占位文件 `README.md`（内容仅 `# IDEA`），**作者尚未上传正式源码**。
* **可行性评估**：好消息是 `IDEA` 的核心数学形式非常紧凑，外显参数模型本质上是**带成对交互项与 Elastic Net 正则的 Logistic 模型 + EM 校准循环 + 相关采样**，完全可以不依赖原仓库，直接使用 Python（`numpy` / `scipy` / `scikit-learn` + OpenAI 兼容 LLM API）从零高保真复现并扩展。

### 1.2 核心数学模型

`IDEA` 的核心思想是不让大语言模型（LLM）直接充当不可解释、不可控的黑盒决策器，而是从 LLM 中提取语义明确的离散决策因子向量 $f = (f_1, \dots, f_N) \in \{0, 1\}^N$，再将二元决策结果 $O \in \{0, 1\}$ 映射为带交互项的透明 Logistic 参数模型：

$$
P_\theta(O = 1 \mid f) = \sigma\left(\alpha + \sum_{j=1}^{N} \beta_j f_j + \sum_{1 \le i < j \le N} \gamma_{ij} f_i f_j\right)
$$

其中：
* $\alpha$：基准截距项（Baseline Intercept）；
* $\beta_j$：因子 $F_j$ 的主效应（Log-Odds 贡献度），原论文理论设定为不加正则化；在我们的数值实现中为避免小样本或共线虚拟变量引发矩阵奇异，对主效应仅施加轻量 $\ell_2$ 稳定正则（默认 `l2_main=0.05`）；
* $\gamma_{ij}$：因子 $F_i$ 与 $F_j$ 的成对交互项系数（协同或冲突效应），对 $\gamma_{ij}$ 施加 **Elastic Net（$\ell_1 + \ell_2$）正则化**，使冗余交互项稀疏归零，兼顾表达力与结构简洁性；
* $\theta = (\alpha, \beta, \gamma)$：外显可编辑的完整决策参数向量。

### 1.3 四大核心算法模块与数据流

```mermaid
flowchart LR
    A["输入场景 S 与条件 C"] --> B["1. 因子识别与验证循环"]
    B -->|"检查区分度与覆盖完备性"| B
    B -->|"收敛得到因子集 F"| C["2. 相关性采样器 (Correlated Sampling)"]
    C -->|"保留因子联合分布并查询 LLM 口头置信度 V"| D["3. EM 口头-数值联合校准"]
    D -->|"E步: 后验潜变量 p / M步: 更新参数 theta"| E["4. 外显透明参数模型 P_theta"]
    E --> F["专家直接数学编辑 (如置零 beta_j 与 gamma_ij)"]
```

1. **因子识别与验证循环（Factor Identification & Verification）**：
   * 针对决策场景 $S$ 与给定条件 $C$，引导 LLM 自动抽取二元因子集 $\mathcal{F} = \{F_1, \dots, F_N\}$。
   * 围绕两个数学准则迭代重构、扩展或剪枝直至收敛：
     * **区分度（Discriminability）**：各因子取值变化应对候选结果产生实质区分；
     * **覆盖完备性（Coverage / Completeness）**：因子配置 $f$ 需覆盖条件 $C$ 中的全部决策相关信息，满足 $P(O_i \mid C, S) = P(O_i \mid f)$。
2. **相关性采样（Correlated Sampling）**：
   * 真实高风险因素往往高度相关（如信用历史与财务背景、年龄与心血管风险），独立采样会产生反常识组合并诱发 LLM 幻觉。
   * 通过保留真实联合分布的相关性采样构造反事实/因子配置查询集，为后续参数估计提供无偏且分布一致的观测。
3. **EM 口头-数值联合校准（Verbal-to-Numeric Calibration via EM）**：
   * LLM 往往擅长输出模糊的口头概率表达 $V^{(k)}$（如 `"highly likely"`、`"unlikely"`），而不擅长直接输出精确校准数值。
   * 引入潜变量 $p^{(k)} \in [0, 1]$ 表示 $V^{(k)}$ 隐含的真实数值概率：
     * **E 步**：基于当前模型参数 $\theta$ 与 LLM 口头输出 $V^{(k)}$，计算潜概率 $p^{(k)}$ 的后验分布；
     * **M 步**：最大化期望完全对数似然，同步更新决策参数 $\theta$ 与“口头表达 $\to$ 数值概率”映射函数。
4. **带数学保证的参数直接编辑（Direct Parameter Editing）**：
   * 相比容易被 LLM 忽略或绕过的 Prompt 软干预，专家可直接对 $\theta$ 施加硬约束（例如令受保护属性对应的 $\beta_j = 0$ 及相关交互项 $\gamma_{ij} = 0$），在数学上严格保证特定因素被彻底排除。

### 1.4 原论文基准数据集与跨领域空白

原论文共评估了 **5 个二元决策数据集**（分为复杂决策与推理两大类）：

| 类别 | 数据集 | 领域 | 样本量 | 原论文是否覆盖 |
| :--- | :--- | :--- | :---: | :---: |
| **复杂决策** | BIGDATA22 | 金融市场/股票预测 | 1,472 | 是 |
| **复杂决策** | Statlog German Credit | 金融信贷审批 | 1,000 | 是 |
| **推理基准** | COMMON2SENSE | 常识推理 | 3,672 | 是 |
| **推理基准** | PLASMA | 过程规划推理 | 1,178 | 是 |
| **推理基准** | TODAY | 时序推理 | 895 | 是 |

> **关键发现**：原版 `IDEA` 仅覆盖了**金融**和**通用推理**，完全未涉及**医疗临床**与**司法量刑/再犯评估**这两大典型的 EU AI Act 高风险领域，且在高风险场景中存在三个明显的算法短板——这正是我们提出改进框架的直接切入点。

---

## 二、跨「医疗 / 金融 / 司法」统一改进框架设计（`HiRisk-IDEA`）

为了契合 *Frontiers in Artificial Intelligence* 对**方法通用性、可解释性与安全伦理合规**的高标准，不能为三个领域各写一套硬编码规则，而应将医疗、金融、司法抽象为**同一个高风险混合决策问题**，在原 `IDEA` 上引入 **3 个领域无关（Domain-Agnostic）的数学组件升级**：

### 2.1 升级一：混合类型因子建模（分段线性基函数与斜率调控）

* **解决的痛点**：原版 `IDEA` 将所有因子强制二值化 $f_j \in \{0, 1\}$。但在医疗（年龄、血压、血糖）、金融（负债率、贷款额度、月收入）与司法（前科次数、年龄）中，连续/有序数值变量的硬截断会损失大量校准信息，且专家无法对局部区间效应做精细调控。
* **数学扩展设计**：
  * 将因子集划分为离散二元子集 $\mathcal{F}_{\text{bin}}$ 与连续/有序数值子集 $\mathcal{F}_{\text{cont}}$。
  * 对每个连续因子 $x_c \in \mathcal{F}_{\text{cont}}$，采用线性主项结合分位数节点 $\{t_{c,1}, \dots, t_{c,K}\}$ 的分段线性 Hinge 基函数（Piecewise Linear Hinge Basis）$g_c(x_c) = w_{c,0} \tilde{x}_c + \sum_{k=1}^K w_{c,k} \widetilde{\max}(0, x_c - t_{c,k})$，扩展为广义加性带交互逻辑回归（GA2M 风格）：
    $$
    P_\theta(O = 1 \mid f_{\text{bin}}, x_{\text{cont}}) = \sigma\left(a \cdot \left[\alpha + \sum_{j \in \mathcal{F}_{\text{bin}}} \beta_j f_j + \sum_{c \in \mathcal{F}_{\text{cont}}} g_c(x_c) + \sum_{u < v} \gamma_{uv} \tilde{f}_u \tilde{f}_v\right] + b\right)
    $$
    其中 $(a > 0, b)$ 为训练集折外（OOF）全局单调校准参数，EM 循环采用**标签锚定的迭代软目标校准**（融合训练标签与保序回归校准后的 LLM 口头置信度）。
* **解锁的专家干预能力**：专家不仅能做 `0/1` 开关式屏蔽，还能通过 `threshold_slope_intervention` 对目标连续因子的全部基函数及关联交互项做**比例斜率缩放**（如放大/收敛特定临床指标或信贷金额的风险敏感度）。

### 2.2 升级二：代理变量感知的零空间正交与软公平去偏（Proxy-Aware Debiasing）

* **解决的痛点**：原版 `IDEA` 在公平性干预时只支持把敏感因子（如性别、种族）系数置零 $\beta_s = 0$。但现实中由于相关性，**代理变量（Proxy Variables）**仍会隐蔽携带敏感信息，导致置零后公平性指标改善有限。
* **数学扩展设计**：
  * 设敏感/受保护因子集合为 $\mathcal{S}$，非敏感业务因子集合为 $\mathcal{R}$。
  * 严格置零敏感主效应 $\beta_s = 0$ 及所有含敏感端交互项 $\gamma_{sj} = 0$（从而在数学结构上保证测试期位级反事实零误差 $\max|p(x)-p(x_{\setminus s})|=0$），并在此基础上提供两种无泄漏去偏策略（仅在训练集 `X_tr` 上估计，绝不接触校准集与测试集）：
    1. **精确 SVD 零空间正交投影（v1）**：对训练集交叉协方差矩阵 $C = \widehat{\text{Cov}}(S, R)$ 做 SVD 分解，构造精确零空间基 $V_{\text{null}}$ 并参数化 $\theta_{\mathcal{R}} = V_{\text{null}} u$，保证 $\|C \theta_{\mathcal{R}}\|_2 = 0$；
    2. **概率空间软代理正则 + 软 DPD 联合优化（v2）**：在目标函数中直接加入可微的概率空间代理相关性惩罚 $\lambda_{\text{corr}}\sum_j \widehat{\text{Cov}}(\sigma(z), \tilde{S}_j)^2$ 与软人口均等差异惩罚 $\lambda_{\text{dpd}}(\bar{p}_{S=1}^{\text{soft}} - \bar{p}_{S=0}^{\text{soft}})^2$，再配合 3 折 OOF 全局单调校准与共享阈值搜索。

### 2.3 升级三：保形预测不确定性拒答门控（Split Conformal Abstention Gate）

* **解决的痛点**：高风险领域最忌讳模型对不确定或边界样本强行给出看似自信的自动裁决。需要一套**有有限样本边际集合覆盖保证的“自动决策 vs. 移交人类专家”门控机制**。
* **数学扩展设计**：
  * 利用完全独立的预留校准集 $\mathcal{D}_{\text{cal}}$，基于校准后的后验概率 $\hat{p}(x)$ 计算非一致性分数 $s(x, y) = 1 - \hat{p}_y(x)$，并取第 $k = \lceil (n_{\text{cal}} + 1)(1 - \alpha) \rceil$ 阶精确次序统计量 $\hat{q}$（当 $k > n_{\text{cal}}$ 时设 $\hat{q} = +\infty$ 输出全标签集）。
  * 在数据可交换性假设下，Split Conformal 严格保证**边际预测集覆盖率** $\Pr\{Y \in \mathcal{C}(X)\} \ge 1 - \alpha$（并界定联合误判概率 $\Pr\{\text{错误} \cap |\mathcal{C}(X)|=1\} \le \alpha$，而非单元素条件错误率 $\le \alpha$）：
    * 若 $|\mathcal{C}(x)| = 1$：模型仅保留单一高置信候选类别，**自动输出决策及因子归因**；
    * 若 $|\mathcal{C}(x)| \ne 1$：触发 **Abstain（拒答移交）**，将疑难样本交由医生 / 审核员 / 法官裁决，并在评估中同时披露拒答率（人工审核负担）与选择性准确率。

---

## 三、跨三领域统一实验设计方案

### 3.1 数据集选择（全部公开、免伦理审批、兼顾原有基准）

| 领域 | 数据集 | 样本形态与构造方式 | 关键干预与公平性设定 |
| :--- | :--- | :--- | :--- |
| **医疗 (Healthcare)** | **Heart Disease (UCI / Framingham) + Stroke / Diabetes** | 将临床结构化指标转为标准化病例文本描述，预测患病/高风险事件 | 连续生理指标（血压、胆固醇、血糖、年龄）单调建模；调整分诊风险阈值；Conformal 移交疑难病例 |
| **金融 (Finance)** | **Statlog German Credit**（沿用 IDEA 原基准） | 1,000 条信贷申请特征转文本描述，预测 Good/Bad Credit | 对保护属性（性别/年龄/外籍身份）及其代理属性（居住时长/职业等）实施正交去偏干预 |
| **司法 (Law)** | **ProPublica COMPAS Recidivism** | 约 6,172 条（预处理后）被告历史记录转文本摘要，预测两年内再犯风险 | 剔除种族/性别及其相关代理变量（如涉案社区、早期逮捕记录相关性），评估假阳性率（FPR）群体平等性 |
| **通用对照 (Reasoning)** | **COMMON2SENSE**（抽取子集，沿用 IDEA 原基准） | 文本条件推理二分类 | 验证在无连续特征和敏感属性时，改进框架不会损伤原版 `IDEA` 的通用推理性能 |

### 3.2 对比 Baseline 矩阵（4 大类）

1. **黑盒大模型直接推理**：Zero-shot / CoT / Self-Consistency（使用与因子抽取同源的底座 LLM，如 Qwen 系列 / Llama-3 系列 / GPT 系列 API）。
2. **传统白盒可解释模型**：Logistic Regression（LR）、Explainable Boosting Machine（EBM / InterpretML）、XGBoost + SHAP（作为纯表格统计模型上界对照）。
3. **软引导对齐方法**：Prompt-based Debiasing / Steering（在 Prompt 中明确要求“忽略性别/种族”或“保守判断”，用于证明软提示无法保证公平与干预遵从性）。
4. **核心顶会主 Baseline**：**原版 `IDEA`（ACL 2026）** 复现版（二元因子 + EM 校准 + 简单置零编辑）。

### 3.3 四维评测指标体系

| 评测维度 | 核心指标 | 检验目标 |
| :--- | :--- | :--- |
| **1. 预测性能** | Accuracy、Macro-F1、AUROC | 证明混合因子 + 校准不输黑盒大模型与强表格模型 |
| **2. 概率校准度** | ECE（Expected Calibration Error）、Brier Score | 证明 EM + 分段连续基函数在高风险概率输出上高度可靠 |
| **3. 数学干预保真度与公平性** | **Intervention Fidelity**（编辑前后与理论公式预测一致性 = 100%）、**DPD**（Demographic Parity Difference）、**EOD**（Equalized Odds Difference / FPR Gap） | 证明**代理感知正交干预**优于原版仅置零 $\beta_s=0$ 及 Prompt 去偏 |
| **4. 人机协同安全边界** | **AURC**（Area Under Risk-Coverage Curve）、固定 Coverage 下的 Error Rate、Conformal 实际经验覆盖率 | 证明 **Conformal Abstention Gate** 能在医疗/金融/司法中有效拦截高不确定性误判 |

### 3.4 消融实验设计（Ablation Study）

在三个高风险领域上做严格的逐步增量消融：
* **Model 0**：Black-box LLM (CoT)
* **Model 1**：`IDEA`（二元因子 + EM 校准）
* **Model 2**：`+ 混合连续单调基函数`（验证 ECE 与 AUROC 提升）
* **Model 3**：`+ 正交代理去偏干预`（验证 DPD / EOD 进一步下降且效用损失最小）
* **Model 4 (`HiRisk-IDEA` 完整版)**：`+ 保形拒答门控`（验证 Risk-Coverage 权衡最优）

---

## 四、面向 *Frontiers in Artificial Intelligence* 的论文结构与工程蓝图

### 4.1 推荐期刊投稿定位与 IMRAD 大纲

* **目标 Section**：优先 **Machine Learning**（或 **Logic and Reasoning in AI**），以 **Original Research（A-Type）** 投稿。
* **建议题目方向**：*HiRisk-IDEA: An Interpretable, Calibrated, and Mathematically Editable Decision Framework for LLMs Across High-Risk Domains*
* **论文结构大纲**：
  1. **Introduction**：从 EU AI Act 高风险 AI（医疗、金融、司法）合规需求切入，指出黑盒 LLM 的三大痛点（未校准、CoT 事后合理化不忠实、Prompt 干预不可靠）；引出 `IDEA` 并指出现有框架在**连续临床/财务变量、代理变量偏见泄露、高风险拒答边界**三方面的共性缺口。
  2. **Methodology (`HiRisk-IDEA`)**：
     * Section 2.1：问题形式化与混合因子提取验证协议；
     * Section 2.2：带分段单调基函数与成对交互项的混合参数模型 + EM 口头-数值校准算法；
     * Section 2.3：代理感知正交去偏干预定理（给出“直接 + 间接代理偏见消除”的数学推导）；
     * Section 2.4：Split Conformal 不确定性拒答门控与人机协同流程。
  3. **Experiments**：统一设置介绍 $\to$ 三领域（医疗/金融/司法）+ 通用对照主结果表 $\to$ 干预保真度与公平性去偏专题实验 $\to$ Risk-Coverage 人机协同曲线 $\to$ 消融实验与因子数量/样本量敏感性分析。
  4. **Case Studies & Interpretability Analysis**：展示 3 张跨领域可视化案例图（分别来自医疗临床、信贷风控、司法评估，展示“提取因子权重图 $\to$ 专家阈值/正交干预前后对比 $\to$ 拒答移交触发示例”）。
  5. **Discussion & Ethics**：讨论计算成本（外显拟合后推理零 LLM 延迟）、对虚假相关性识别的局限、以及在真实医院/银行/法院审计流程中的部署建议。

### 4.2 后续可直接动工的 Python 工程目录蓝图

下一步开始写代码时，建议在 `e:\Frontiers in Artificial Intelligence` 下采用如下模块化架构：

```text
hirisk_idea/
├── configs/                  # 各领域数据集路径、LLM API 配置、超参数 YAML
├── data/                     # 数据下载与统一格式化脚本 (医疗/金融/司法/常识)
│   └── text_serializer.py    # 将表格特征统一序列化为自然语言病例/申请/案卷文本
├── llm/                      # LLM 接口封装、缓存与口头置信度 Prompt 模板
├── core/
│   ├── factor_extractor.py   # 混合因子 (二元+连续) 提取与区分度/覆盖度验证循环
│   ├── sampler.py            # 保留联合分布的 Correlated Sampling
│   ├── em_calibrator.py      # EM 算法 (E步潜变量估计 + M步 Elastic Net GA2M 拟合)
│   ├── intervention.py       # 参数直编、连续斜率/阈值编辑、正交代理去偏投影
│   └── conformal_gate.py     # Split Conformal 校准与拒答移交门控
├── baselines/                # CoT、Prompt-Debias、LR/EBM/XGBoost、原版 IDEA 对照
├── eval/                     # Accuracy/AUROC、ECE、DPD/EOD、AURC 评估与作图脚本
└── run_experiment.py         # 一键跨领域运行与消融实验入口
```
