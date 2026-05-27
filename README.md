# 航空发动机剩余寿命（RUL）预测

基于 **STGNN（MSTCN + GAT + Transformer）** 的航空发动机剩余使用寿命预测模型，使用 NASA C-MAPSS 数据集。

## 项目结构

```
RUL_Prediction/
├── data/                # 数据仓库（raw 原始数据 / processed 预处理数据）
├── core_models/         # 模型零件库（MSTCN, GAT, Transformer, STGNN）
├── utils/               # 工具箱（数据处理、损失函数、评估指标）
├── configs/             # 全局配置
├── scripts/             # 训练与评估脚本
├── notebooks/           # 可视化分析
├── saved_models/        # 训练好的模型权重
└── logs/                # 运行日志
```

## 环境配置

```bash
# 创建虚拟环境
conda create -n rul_env python=3.10 -y
conda activate rul_env

# 安装依赖
pip install -r requirements.txt
```

## 数据集

NASA C-MAPSS 数据集（FD001 ~ FD004），存放在 `data/raw/` 下。

## 模型架构

- **MSTCN**: 多尺度时间卷积网络，提取局部时序特征
- **GAT**: 图注意力网络，建模传感器间空间依赖
- **Transformer**: 捕获全局时序依赖
- **损失函数**: MSE + NASA Asymmetric Score
- **迁移学习**: LMMD（局部最大均值差异）子域自适应
