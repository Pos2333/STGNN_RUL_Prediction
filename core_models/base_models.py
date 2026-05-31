# ============================================================
# core_models/base_models.py —— 基线模型
# ============================================================
# TODO 2 阶段仅包含基础 LSTM 模型
# 后续 TODO 3 会新增 MSTCN / GAT / Transformer 等模块
# ============================================================

import torch
import torch.nn as nn


# ============================================================
# 基础 LSTM 模型 —— 用于 RUL 预测的基线
# ============================================================
class BasicLSTM(nn.Module):
    """
    一个简单但完整的 LSTM 模型，用于 C-MAPSS RUL 预测基线

    结构:
        输入 [batch, window_size, num_features]
          ↓
        LSTM 层（可堆叠多层）
          ↓
        取最后一个时间步的隐状态
          ↓
        全连接层 → 输出 [batch, 1]（预测 RUL 值）
          ↓
        ReLU 激活（保证输出非负，因为 RUL >= 0）
    """

    def __init__(self, input_dim, hidden_dim=128, num_layers=3, dropout=0.3):
        """
        参数:
            input_dim:   输入特征维度（= NUM_FEATURES = 17）
            hidden_dim:  LSTM 隐藏层维度
            num_layers:  LSTM 堆叠层数
            dropout:     LSTM 层间 dropout（num_layers > 1 时生效）
        """
        super(BasicLSTM, self).__init__()

        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        # ---- LSTM 层 ----
        # batch_first=True: 输入输出格式为 [batch, seq_len, features]
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )

        # ---- 全连接输出头 ----
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),    # 输出单个 RUL 值
            nn.ReLU()                           # RUL 非负约束
        )

    def forward(self, x):
        """
        前向传播

        参数:
            x: 输入特征 [batch_size, window_size, input_dim]
               例：[256, 30, 17]

        返回:
            output: 预测 RUL [batch_size, 1]
        """
        # LSTM 前向传播
        # lstm_out: [batch, window_size, hidden_dim]
        # (h_n, c_n): 最后一层最终隐状态
        lstm_out, _ = self.lstm(x)

        # 取最后一个时间步的输出（包含整条序列的信息）
        last_hidden = lstm_out[:, -1, :]  # [batch, hidden_dim]

        # 通过全连接层得到 RUL 预测值
        output = self.fc(last_hidden)  # [batch, 1]

        return output


# ============================================================
# 测试入口
# ============================================================
if __name__ == '__main__':
    print("🧪 基础 LSTM 模型自测")

    # 模拟输入: [batch=4, window=30, features=17]
    dummy_input = torch.randn(4, 30, 17)
    print(f"输入形状: {dummy_input.shape}")

    # 实例化模型
    model = BasicLSTM(input_dim=17, hidden_dim=128, num_layers=3, dropout=0.3)
    print(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")

    # 前向传播测试
    output = model(dummy_input)
    print(f"输出形状: {output.shape}")  # 期望: [4, 1]
    print(f"输出值: {output.flatten().tolist()}")
