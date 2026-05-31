# ============================================================
# utils/loss_functions.py —— 损失函数集合
# ============================================================
# TODO 2 阶段仅包含:
#   1. MSE 损失（均方误差）
#   2. NASA C-MAPSS 非对称评分损失
#   3. 组合损失: 0.5 * MSE + 0.5 * NASA_Score
#
# ⚠️ 注意：LMMD 迁移学习损失在 TODO 5 才会加入，此处绝不提前写入！
# ============================================================

import torch
import torch.nn as nn


# ============================================================
# 1. NASA C-MAPSS 非对称评分函数
# ============================================================
def nasa_score_loss(y_pred, y_true):
    """
    计算 NASA C-MAPSS 数据集官方定义的非对称评分（用作损失函数）

    评分规则:
      - 如果预测 RUL < 真实 RUL（过早预测，d < 0）:
          score = exp(-d / 13) - 1
      - 如果预测 RUL >= 真实 RUL（过晚预测，d >= 0）:
          score = exp(d / 10) - 1

    含义：过晚预测（发动机已损坏才报警）比过早预测的惩罚更重
          （分母 10 < 13，所以 d>0 时指数增长更快）

    参数:
        y_pred: 模型预测的 RUL 值 [batch_size] 或 [batch_size, 1]
        y_true: 真实 RUL 值 [batch_size] 或 [batch_size, 1]

    返回:
        score_mean: 批次内平均评分（标量）
    """
    # 统一展平为一维
    y_pred = y_pred.view(-1)
    y_true = y_true.view(-1)

    # 误差 = 预测值 - 真实值
    d = y_pred - y_true

    # 分段计算非对称评分
    # torch.where(条件, 真分支, 假分支)
    scores = torch.where(
        d < 0,
        torch.exp(-d / 13.0) - 1.0,   # 过早预测
        torch.exp(d / 10.0) - 1.0      # 过晚预测
    )

    return scores.mean()


# ============================================================
# 2. MSE 损失（均方误差）
# ============================================================
class MSELoss(nn.Module):
    """
    MSE 损失封装，与 PyTorch 原生 nn.MSELoss 保持一致
    单独封装便于后续统一管理
    """
    def __init__(self):
        super(MSELoss, self).__init__()
        self.mse = nn.MSELoss()

    def forward(self, y_pred, y_true):
        return self.mse(y_pred, y_true)


# ============================================================
# 3. 组合损失: 0.5 * MSE + 0.5 * NASA_Score
# ============================================================
class CombinedLoss(nn.Module):
    """
    TODO 2 阶段的主损失函数
    loss = MSE_WEIGHT * MSE + NASA_SCORE_WEIGHT * NASA_Score

    权重默认为 0.5 / 0.5，可在 configs/config.py 中调整
    """
    def __init__(self, mse_weight=0.5, nasa_weight=0.5):
        """
        参数:
            mse_weight: MSE 损失的权重
            nasa_weight: NASA Score 损失的权重
        """
        super(CombinedLoss, self).__init__()
        self.mse_weight = mse_weight
        self.nasa_weight = nasa_weight
        self.mse_fn = nn.MSELoss()

    def forward(self, y_pred, y_true):
        """
        计算组合损失

        参数:
            y_pred: 模型预测值 [batch_size, 1]
            y_true: 真实标签   [batch_size, 1]

        返回:
            total_loss: 组合损失（标量）
        """
        # MSE 部分
        mse = self.mse_fn(y_pred, y_true)

        # NASA Score 部分
        nasa = nasa_score_loss(y_pred, y_true)

        # 加权求和
        total_loss = self.mse_weight * mse + self.nasa_weight * nasa

        return total_loss


# ============================================================
# 测试入口
# ============================================================
if __name__ == '__main__':
    print("🧪 损失函数自测")

    # 模拟预测值和真实值
    pred = torch.tensor([[100.0], [50.0], [10.0]])
    true = torch.tensor([[120.0], [40.0], [15.0]])

    print(f"预测值: {pred.flatten().tolist()}")
    print(f"真实值: {true.flatten().tolist()}")

    # 测试 MSE
    mse_loss = MSELoss()(pred, true)
    print(f"MSE 损失: {mse_loss.item():.4f}")

    # 测试 NASA Score
    nasa = nasa_score_loss(pred, true)
    print(f"NASA Score 损失: {nasa.item():.4f}")

    # 测试组合损失
    combined = CombinedLoss()(pred, true)
    print(f"组合损失 (0.5*MSE + 0.5*NASA): {combined.item():.4f}")
