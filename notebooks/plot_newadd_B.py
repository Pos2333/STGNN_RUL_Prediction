# -*- coding: utf-8 -*-
# ============================================================
# notebooks/plot_newadd_B.py —— 新增结果展示图（B 类：训练过程）
# ------------------------------------------------------------
#   图 B1：STGNN 训练收敛曲线（FD001）
#           绘制 训练损失 / 验证损失 随 epoch 的变化（对数轴），
#           并标注验证损失最低（最佳）的轮次，展示训练稳定收敛
#           与早停/最优模型选取机制。
# ------------------------------------------------------------
# 数据来源：logs/stgnn_v2_FD001_*.json（train_losses / val_losses）
# 运行方式：
#   python notebooks/plot_newadd_B.py
# 输出：notebooks/figures/newadd_B1.png
# ============================================================
import os
import sys
import glob
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

# 解决 Windows 下 OpenMP 运行库重复加载冲突（本脚本虽未用 torch，但保持一致）
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

# ============================================================
# 学术风格 + 中文字体
# ============================================================
sns.set_theme(style='whitegrid', context='paper', font_scale=1.1,
              rc={'axes.edgecolor': '0.15', 'grid.alpha': 0.2,
                  'figure.facecolor': 'white', 'axes.facecolor': '#fafafa'})
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOGS_DIR = os.path.join(PROJ_ROOT, 'logs')
FIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figures')
os.makedirs(FIG_DIR, exist_ok=True)

C = {'blue': '#1F77B4', 'red': '#D62728', 'green': '#2CA02C',
     'orange': '#FF7F0E', 'dark': '#2C3E50', 'gray': '#7F8C8D'}


def find_latest_log(pattern='stgnn_v2_FD001_*.json'):
    """自动查找 logs 目录中最新的匹配日志文件"""
    files = sorted(glob.glob(os.path.join(LOGS_DIR, pattern)))
    if not files:
        raise FileNotFoundError(f"logs 目录中找不到 {pattern}，请先训练模型。")
    return files[-1]


# ============================================================
# 图 B1：训练收敛曲线
# ============================================================
def plot_B1(log_path=None):
    print("\n" + "=" * 60)
    print("  图 B1: STGNN 训练收敛曲线（FD001）")
    print("=" * 60)

    if log_path is None:
        log_path = find_latest_log()
    print(f"  数据来源: {os.path.relpath(log_path, PROJ_ROOT)}")

    d = json.load(open(log_path, encoding='utf-8'))
    train = np.asarray(d['train_losses'], dtype=float)
    val = np.asarray(d['val_losses'], dtype=float)
    epochs = np.arange(1, len(train) + 1)

    best_idx = int(np.argmin(val))          # 验证损失最低的轮次
    best_epoch = best_idx + 1
    print(f"  共 {len(train)} 轮, 最佳轮次 {best_epoch}, "
          f"val loss = {val[best_idx]:.2f}")

    # 验证损失滚动平均（平滑震荡，突出整体收敛趋势）
    def rolling_mean(x, w=5):
        return np.convolve(x, np.ones(w) / w, mode='same')

    fig, ax = plt.subplots(figsize=(11, 6.4))
    ax.plot(epochs, train, color=C['blue'], lw=2.2, label='训练损失 (train loss)')
    # 原始验证损失（细线半透明）+ 平滑版（粗线）
    ax.plot(epochs, val, color=C['red'], lw=1.0, alpha=0.35, label=None)
    ax.plot(epochs, rolling_mean(val), color=C['red'], lw=2.4,
            label='验证损失 (val loss, 5 轮滑动平均)')

    # 最佳轮次标注（早停/最优模型选取点）
    ax.axvline(best_epoch, color=C['dark'], lw=1.4, linestyle='--', alpha=0.85)
    ax.scatter([best_epoch], [val[best_idx]], color=C['red'], s=70, zorder=5,
               edgecolors='white', linewidth=1.2)
    ax.annotate(f'最佳轮次 = {best_epoch}\nval loss = {val[best_idx]:.1f}',
                xy=(best_epoch, val[best_idx]), xytext=(best_epoch * 0.55, val[best_idx] * 3.2),
                fontsize=10, fontweight='bold', color=C['dark'],
                arrowprops=dict(arrowstyle='->', color=C['dark'], lw=1.2),
                bbox=dict(boxstyle='round,pad=0.35', facecolor='white',
                          edgecolor='gray', alpha=0.9))

    # 对数轴：联合损失从 ~3.6e3 收敛到 ~1e2，动态范围大
    ax.set_yscale('log')
    ax.set_xlabel('训练轮次 Epoch', fontsize=12)
    ax.set_ylabel('联合损失（对数轴）', fontsize=12)
    ax.set_title('STGNN 训练收敛曲线（FD001，MSE + NASA Score 联合损失）\n'
                 '验证损失震荡来自学习率调度（ReduceLROnPlateau）与批次噪声，平滑后整体收敛',
                 fontsize=13, fontweight='bold')
    ax.legend(loc='upper right', fontsize=10, framealpha=0.9)
    ax.grid(True, which='both', alpha=0.3)

    # 角标：损失下降倍数
    ax.text(0.02, 0.95,
            f'训练损失下降约 {train[0] / train[-1]:,.0f} 倍\n'
            f'验证损失最低 {val[best_idx]:.1f}',
            transform=ax.transAxes, va='top', ha='left', fontsize=10.5,
            fontweight='bold', color=C['dark'],
            bbox=dict(boxstyle='round,pad=0.4', facecolor='white',
                      edgecolor='gray', alpha=0.9))

    fig.tight_layout()
    out = os.path.join(FIG_DIR, 'newadd_B1.png')
    fig.savefig(out, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"  💾 已保存 → {out}")


# ============================================================
# 主流程
# ============================================================
if __name__ == '__main__':
    print("=" * 60)
    print("  STGNN 结果展示图（B 类：训练过程）")
    print("=" * 60)

    plot_B1()

    print("\n🎉 B 类图表生成完毕！")
