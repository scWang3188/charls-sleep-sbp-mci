# Member 2 — Outcome & Covariates / 分析报告（暂定版）

**状态：PROVISIONAL / 暂定，不可直接作为符合 Proposal 的最终模型标签。**

## 数据与质量检查

- 数据输入：`CHARLS_SLEEP_SBP_MCI_DATA.csv`，4,205 人，3,316 个家庭。
- **关键问题：3,016 个原始 `ID` 以科学计数法保存，存在 ID 碰撞。** 用 `hhid` + 补足三位的 `pn` 重建 ID；重建后 4,205 个唯一 ID。`ID_original` 保留原始值，`hhidpn` 同步修正。
- 2015、2018 认知分数都为 orientation (0–4) + serial sevens (0–5)，总分 0–9。无评分缺失。

## 参考样本（暂定）

- **Proposal 正式要求：在筛选 2018 年结果之前，从 2015 年年龄和认知有效的更广泛样本池按家庭抽取 20%。** 当前仅有已限制 2018 认知、三期睡眠和血压完整的 4,205 人，因此只能在当前数据池中示范抽取；不能将此 cutoff 视为最终结果。
- Seed `20261114`；抽取 663 / 3,316 个家庭（20%，按家庭数量）；对应 845 / 4,205 人（按人数比例 20.10%）。抽样与 cutoff 仅使用 2015 年及以前的信息。
- 先按 2015 年年龄分组，每 5 岁一组；参考样本不足 30 人的组与相邻年龄组合并。cutoff = 2015 年同年龄组平均分 − 1 × 样本标准差。

## 暂定标签结果

- 参考样本：845 人，全部排除于预测建模。
- 非参考样本中 2015 年已存在认知障碍：511 人，排除。
- 暂定预测队列：2,849 人。
- 新发认知障碍（2018 评分 ≤ 同一个 2015 年年龄组 cutoff）：526 人；事件率 18.46%（**仅作为暂定计算结果，不应引用为正式研究发现**）。
- 没有新发：2,323 人。

## 协变量

- 2015 年及之前变量（连同 baseline cognition）保留原始缺失，详见 `member2_covariate_missingness.csv`。
- `r3rural2` 表示 rural hukou，是居住地代理指标，不能直接当作实际住址。
- `r3vgact_c`, `r3mdact_c`, `r3ltact_c` 存在较多缺失，须与代码本/原问卷核查跳题逻辑；且目前看到的值可能是 indicator 0/1，不能未核实就称为每周天数。
- `ht_cm2015`, `ht_med2015`, `ht_none2015` 未询问/未诊断引起结构性缺失：**不在整份数据上直接填 0**。与 Member 3/4 协商变量编码。
- 所有填补/标准化/编码应在交叉验证训练折内部拟合，避免 leakage。

## 交付文件

- `member2_all_participants_provisional.csv`: 全样本标记（含参考、排除原因）。
- `member2_reference_sample_PROVISIONAL.csv`: 暂定参考样本。
- `member2_age_cutoffs_PROVISIONAL.csv`: 暂定年龄组 cutoff 统计。
- `member2_prediction_dataset_PROVISIONAL.csv`: 暂定建模候选队列，含 0/1 outcome，**不可当作终版**。
- `member2_covariate_missingness.csv`: 仅对暂定预测队列作协变量缺失分析。
- `member2_analysis.py` / `member2_analysis.ipynb`: 可复现计算。

## 正式版仍需的数据

Member 1 需提供 2015 年年龄和认知有效的、**尚未按 2018 年认知和三期暴露完整性筛选**的受访者（至少 `hhid`, `pn`, `r1agey`, `r3agey`, `r3orient`, `r3ser7`），从该总体重新抽取参考家庭，再把最终 cutoff 应用于预测队列。最理想的是完整候选池的特征数据及采样设计记录。随后需重新计算样本量、事件数及缺失报告。

- 年龄端点：参考样本最大年龄组为 75–89 岁，数据集中 90 岁及以上个体暂时使用最近的 75–89 组 cutoff；正式分析须在更大参考样本池中重估。
