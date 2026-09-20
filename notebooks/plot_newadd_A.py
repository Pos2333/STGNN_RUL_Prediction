# -*- coding: utf-8 -*-
# ============================================================
# notebooks/plot_newadd_A.py —— 新增结果展示图（A 类：预测结果“成绩单”）
# ------------------------------------------------------------
#   图 A1：典型发动机完整退化预测轨迹（FD001 训练集）
#           选取 短/中/长 寿命 3 台代表性发动机，
#           绘制“真实截断 RUL vs STGNN 预测 RUL”随 cycle 的变化曲线，
#           直观展示模型对退化趋势的跟踪能力。
#   图 A2：全测试集 预测 vs 真实 散点图（含 45° 理想线与拟合线）
#   图 A3：预测误差分布（直方图 + KDE，标注均值/偏度/RMSE/Score）
#   图 A4：预测误差随退化阶段（RUL 子域）的箱线图
#   图 A5：预测误差随真实 RUL 的包络图（FD001 测试集）
#           以真实剩余寿命为横轴，观察预测误差的分布与变化，
#           展示“越接近失效，预测越准（误差带收窄）”。
# ------------------------------------------------------------
# 设计原则：仅聚焦 STGNN 自身预测结果，不与其他模型对比（符合老师要求）。
# 运行方式：
#   python notebooks/plot_newadd_A.py
# 输出：notebooks/figures/newadd_A1.png / newadd_A5.png
# ============================================================
import os
# 解决 Windows 下 OpenMP 运行库重复加载冲突（torch + numpy/MKL 共用 libiomp5md.dll）
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from torch.utils.data import TensorDataset, DataLoader

# ============================================================
# 学术风格 + 中文字体
# ============================================================
sns.set_theme(style='whitegrid', context='paper', font_scale=1.1,
              rc={'axes.edgecolor': '0.15', 'grid.alpha': 0.2,
                  'figure.facecolor': 'white', 'axes.facecolor': '#fafafa'})
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJ_ROOT)

from configs.config import (
    NUM_SENSORS, BATCH_SIZE, RANDOM_SEED, WINDOW_SIZE,
    MSTCN_NUM_CHANNELS, MSTCN_KERNEL_SIZES, MSTCN_DROPOUT,
    GAT_HIDDEN_DIM, GAT_HEADS, GAT_DROPOUT,
    TRANSFORMER_D_MODEL, TRANSFORMER_NHEAD, TRANSFORMER_NUM_LAYERS,
    TRANSFORMER_DROPOUT, FC_HIDDEN_DIM,
)
from core_models.stgnn_full import STGNN
from utils.metrics import compute_rmse, compute_nasa_score

# 固定随机种子（保证可复现）
torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"设备: {DEVICE}")

FIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figures')
os.makedirs(FIG_DIR, exist_ok=True)
PROCESSED_DIR = os.path.join(PROJ_ROOT, 'data', 'processed')
RAW_DIR = os.path.join(PROJ_ROOT, 'data', 'raw')
MODEL_DIR = os.path.join(PROJ_ROOT, 'saved_models')

# 统一配色
C = {'blue': '#1F77B4', 'red': '#D62728', 'green': '#2CA02C',
     'orange': '#FF7F0E', 'purple': '#9467BD', 'dark': '#2C3E50', 'gray': '#7F8C8D'}


# ============================================================
# 1. 模型构建与推理
# ============================================================
def build_stgnn_v2():
    """构建论文最终版 STGNN（MSTCN + GAT，关闭 Transformer）"""
    return STGNN(
        num_sensors=NUM_SENSORS, num_op_settings=3,
        mstcn_channels=MSTCN_NUM_CHANNELS, mstcn_kernels=MSTCN_KERNEL_SIZES,
        mstcn_dropout=MSTCN_DROPOUT,
        gat_hidden=GAT_HIDDEN_DIM, gat_heads=GAT_HEADS, gat_dropout=GAT_DROPOUT,
        trans_d_model=TRANSFORMER_D_MODEL, trans_nhead=TRANSFORMER_NHEAD,
        trans_num_layers=TRANSFORMER_NUM_LAYERS, trans_dropout=TRANSFORMER_DROPOUT,
        use_mstcn=True, use_gat=True, use_transformer=False, fc_hidden=FC_HIDDEN_DIM
    ).to(DEVICE)


def load_edge_index(subset='FD001'):
    """加载 Spearman 拓扑图边索引 [2, E]"""
    graph = torch.load(os.path.join(PROCESSED_DIR, f'{subset}_train_graph.pt'),
                       weights_only=False)
    return graph['edge_index']


def predict_model(model, X, edge_index, return_feat=False):
    """对窗口样本 X 做批量推理

    参数:
        X: [N, WINDOW, 17]
    返回:
        pred: [N]  或  (pred, feat)
    """
    loader = DataLoader(TensorDataset(torch.tensor(X, dtype=torch.float32)),
                        batch_size=BATCH_SIZE, shuffle=False)
    model.eval()
    preds, feats = [], []
    with torch.no_grad():
        for (Xb,) in loader:
            Xb = Xb.to(DEVICE)
            ei = edge_index.to(DEVICE)
            if return_feat:
                p, f = model(Xb, ei, return_feat=True)
                feats.append(f.cpu().numpy())
            else:
                p = model(Xb, ei)
            preds.append(p.cpu().numpy())
    pred = np.concatenate(preds).reshape(-1)
    if return_feat:
        return pred, np.concatenate(feats, axis=0)
    return pred


# ============================================================
# 2. 将训练集滑窗样本重建为“逐发动机轨迹”
# ============================================================
def rebuild_train_engine_windows(subset='FD001'):
    """根据原始 train_{subset}.txt 的 (unit, cycle)，把训练滑窗样本切分为逐发动机序列

    原理：data_processor.build_sliding_windows 中样本按 unit 升序、unit 内窗口升序排列，
          因此可按每台发动机的窗口数（life - WINDOW + 1）依次切分 npz 的 X。
    返回:
        dict: unit -> {X, y, end_cycle, life}
              X/y: 该发动机的窗口样本与截断 RUL 标签
              end_cycle: 每个窗口末端对应的 cycle（1-based）
    """
    arr = np.loadtxt(os.path.join(RAW_DIR, f'train_{subset}.txt'))
    units = arr[:, 0].astype(int)
    cycles = arr[:, 1].astype(int)

    data = np.load(os.path.join(PROCESSED_DIR, f'{subset}_train.npz'))
    X, y = data['X'], data['y']

    result = {}
    ptr = 0
    for u in np.unique(units):
        mask = units == u
        life = int(mask.sum())
        if life < WINDOW_SIZE:
            continue
        n_win = life - WINDOW_SIZE + 1
        # 第 i 个窗口（0-based）覆盖原始行 [i, i+WINDOW-1]，末端 cycle = 原始第 i+WINDOW 个 cycle
        unit_cycles = cycles[mask]
        end_cycles = unit_cycles[WINDOW_SIZE - 1:]
        result[u] = {
            'X': X[ptr:ptr + n_win],
            'y': y[ptr:ptr + n_win],
            'end_cycle': end_cycles,
            'life': life,
        }
        ptr += n_win
    assert ptr == len(X), f"切分不匹配: {ptr} != {len(X)}"
    print(f"  {subset} 训练轨迹重建完成: {len(result)} 台发动机")
    return result


def pick_representative_engines(engine_data, positions=(1 / 8, 1 / 2, 1 - 2 / 8)):
    """按寿命分位选取 短/中/长 3 台代表性发动机

    返回: 已按寿命排序的 unit 列表
    """
    order = sorted(engine_data.items(), key=lambda kv: kv[1]['life'])
    n = len(order)
    picks = []
    for p in positions:
        idx = min(int(p * n), n - 1)
        picks.append(order[idx][0])
    # 去重并保持顺序
    seen, uniq = set(), []
    for u in picks:
        if u not in seen:
            seen.add(u)
            uniq.append(u)
    return uniq


# ============================================================
# 图 A1：典型发动机完整退化预测轨迹
# ============================================================
def plot_A1(model, edge_index):
    print("\n" + "=" * 60)
    print("  图 A1: 典型发动机完整退化预测轨迹（短/中/长寿命）")
    print("=" * 60)

    engine_data = rebuild_train_engine_windows('FD001')
    picks = pick_representative_engines(engine_data)

    fig, axes = plt.subplots(1, len(picks), figsize=(18, 5.2), sharey=True)
    if len(picks) == 1:
        axes = [axes]

    for ax, u in zip(axes, picks):
        d = engine_data[u]
        # 推理该发动机全部窗口样本 → 预测 RUL 轨迹
        y_pred = predict_model(model, d['X'], edge_index)
        y_true = d['y']                      # 截断 RUL 标签
        x = d['end_cycle']                   # 窗口末端 cycle
        rmse = compute_rmse(y_pred, y_true)
        score = compute_nasa_score(y_pred, y_true)

        # 真实截断 RUL（阶梯线，虚线）
        ax.step(x, y_true, where='post', color=C['dark'], lw=1.8,
                linestyle='--', alpha=0.85, label='真实 RUL（截断）')
        # STGNN 预测 RUL（实线）
        ax.plot(x, y_pred, color=C['blue'], lw=2.2, label='STGNN 预测 RUL')
        # 失效点标注
        ax.scatter(x[-1], 0, color=C['red'], s=70, zorder=5,
                   edgecolors='white', linewidth=1.2)
        ax.set_title(f"Engine #{u}  ·  寿命 {d['life']} cycles\nRMSE = {rmse:.2f}",
                     fontsize=12, fontweight='bold', pad=8)
        ax.set_xlabel('运行周期 Cycle')
        ax.set_ylim(-5, 125)
        ax.grid(True, alpha=0.3)

    axes[0].set_ylabel('剩余寿命 RUL')
    axes[0].legend(loc='upper right', fontsize=9, framealpha=0.9)
    fig.suptitle('STGNN 在典型发动机上的退化预测轨迹（FD001）',
                 fontsize=14, fontweight='bold', y=1.03)
    fig.tight_layout()
    out = os.path.join(FIG_DIR, 'newadd_A1.png')
    fig.savefig(out, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"  💾 已保存 → {out}")
    return picks


# ============================================================
# 图 A5：预测误差随真实 RUL 的包络图
# ============================================================
def plot_A5(model, edge_index):
    print("\n" + "=" * 60)
    print("  图 A5: 预测误差随真实 RUL 的包络图（按失效对齐）")
    print("=" * 60)

    tdata = np.load(os.path.join(PROCESSED_DIR, 'FD001_test.npz'))
    X_test = tdata['X']          # [100, 30, 17]
    # 真实剩余寿命口径：更真实地展示“距失效”误差（健康段低估源于 RUL 截断）
    true_rul = tdata['true_rul']

    y_pred = predict_model(model, X_test, edge_index)
    err = y_pred - true_rul      # 预测误差（真实 RUL 口径）
    rmse = compute_rmse(y_pred, true_rul)
    score = compute_nasa_score(y_pred, true_rul)
    print(f"  测试集(真实RUL口径): RMSE={rmse:.2f}, NASA Score={score:.2f}")

    # 按真实 RUL 排序后做滚动窗口统计，得到包络带
    order = np.argsort(true_rul)
    tr_s = true_rul[order]
    err_s = err[order]

    win = 20          # 滚动窗口样本数
    step = 5          # 滑动步长
    centers, med, q25, q75 = [], [], [], []
    for i in range(0, len(tr_s) - win, step):
        seg = err_s[i:i + win]
        centers.append(tr_s[i:i + win].mean())
        med.append(np.median(seg))
        q25.append(np.percentile(seg, 25))
        q75.append(np.percentile(seg, 75))

    fig, ax = plt.subplots(figsize=(11, 6.2))
    # 散点：每个测试发动机一个点
    ax.scatter(true_rul, err, s=42, alpha=0.55, color=C['blue'],
               edgecolors='white', linewidth=0.6, label='单个测试发动机')
    # 25~75 分位包络带
    ax.fill_between(centers, q25, q75, color=C['blue'], alpha=0.18,
                    label='25%~75% 分位区间')
    # 中位数趋势线
    ax.plot(centers, med, color=C['red'], lw=2.2,
            label='误差中位数（滚动窗口）')
    # 零误差参考线
    ax.axhline(0, color=C['dark'], lw=1.2, linestyle='--', alpha=0.7)

    ax.set_xlabel('真实剩余寿命 RUL（距失效周期）', fontsize=12)
    ax.set_ylabel('预测误差 = 预测 RUL - 真实 RUL', fontsize=12)
    ax.set_title('STGNN 预测误差随剩余寿命的包络（FD001 测试集，真实 RUL 口径）\n'
                 '越接近失效误差带收窄至 0 附近；健康段低估源于 RUL 截断（Rmax=125）',
                 fontsize=13, fontweight='bold', pad=12)
    ax.legend(loc='upper right', fontsize=9, framealpha=0.9)
    ax.grid(True, alpha=0.3)

    # 角标标注整体指标
    ax.text(0.02, 0.96, f"RMSE = {rmse:.2f}\nNASA Score = {score:.1f}",
            transform=ax.transAxes, va='top', ha='left', fontsize=11,
            fontweight='bold', color=C['dark'],
            bbox=dict(boxstyle='round,pad=0.4', facecolor='white',
                      edgecolor='gray', alpha=0.9))

    fig.tight_layout()
    out = os.path.join(FIG_DIR, 'newadd_A5.png')
    fig.savefig(out, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"  💾 已保存 → {out}")


# ============================================================
# 图 A2：全测试集 预测 vs 真实 散点图（含 45° 理想线与拟合线）
# ============================================================
def plot_A2(model, edge_index):
    print("\n" + "=" * 60)
    print("  图 A2: 全测试集 预测 vs 真实 散点图")
    print("=" * 60)

    tdata = np.load(os.path.join(PROCESSED_DIR, 'FD001_test.npz'))
    X_test, y_test = tdata['X'], tdata['y']
    y_pred = predict_model(model, X_test, edge_index)
    rmse = compute_rmse(y_pred, y_test)
    score = compute_nasa_score(y_pred, y_test)
    corr = np.corrcoef(y_pred, y_test)[0, 1]

    # 一阶线性拟合（观察整体偏差趋势）
    coef = np.polyfit(y_test, y_pred, 1)
    fit_x = np.linspace(0, 125, 100)
    fit_y = np.polyval(coef, fit_x)

    fig, ax = plt.subplots(figsize=(8.6, 8))
    ax.scatter(y_test, y_pred, s=55, alpha=0.72, color=C['blue'],
               edgecolors='white', linewidth=0.6, label='测试发动机')
    ax.plot([0, 125], [0, 125], color=C['dark'], lw=1.8, linestyle='--',
            label='理想预测（y = x）')
    ax.plot(fit_x, fit_y, color=C['red'], lw=1.8,
            label=f'线性拟合 y = {coef[0]:.2f}x + {coef[1]:.1f}')

    ax.set_xlim(-5, 130)
    ax.set_ylim(-5, 130)
    ax.set_aspect('equal', adjustable='box')
    ax.set_xlabel('真实 RUL（截断至 125）', fontsize=12)
    ax.set_ylabel('STGNN 预测 RUL', fontsize=12)
    ax.set_title('STGNN 预测 vs 真实（FD001 测试集）', fontsize=13, fontweight='bold')
    # 图例放图外底部，避免与角标文本框重叠
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, -0.13), ncol=3,
              fontsize=9, framealpha=0.9)
    ax.grid(True, alpha=0.3)

    # 角标文本框放左上角空白区
    ax.text(0.03, 0.97, f"RMSE = {rmse:.2f}\nNASA Score = {score:.1f}\n"
                        f"相关系数 r = {corr:.3f}",
            transform=ax.transAxes, va='top', ha='left', fontsize=11,
            fontweight='bold', color=C['dark'],
            bbox=dict(boxstyle='round,pad=0.4', facecolor='white',
                      edgecolor='gray', alpha=0.92))
    fig.tight_layout()
    out = os.path.join(FIG_DIR, 'newadd_A2.png')
    fig.savefig(out, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"  💾 已保存 → {out}")


# ============================================================
# 图 A3：预测误差分布（直方图 + KDE）
# ============================================================
def plot_A3(model, edge_index):
    from scipy.stats import skew
    print("\n" + "=" * 60)
    print("  图 A3: 预测误差分布（直方图 + KDE）")

    tdata = np.load(os.path.join(PROCESSED_DIR, 'FD001_test.npz'))
    X_test = tdata['X']
    true_rul = tdata['true_rul']   # 真实剩余寿命（原始 RUL，不截断）
    y_pred = predict_model(model, X_test, edge_index)
    err = y_pred - true_rul        # 预测误差（真实 RUL 口径）
    rmse = compute_rmse(y_pred, true_rul)
    score = compute_nasa_score(y_pred, true_rul)
    frac_small = float(np.mean(np.abs(err) <= 10) * 100)  # 误差落在 ±10 内占比

    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    sns.histplot(err, bins=25, kde=True, color=C['blue'], alpha=0.55,
                 edgecolor='white', linewidth=0.8, ax=ax)
    ax.axvline(0, color=C['dark'], lw=1.4, linestyle='--', label='零误差')
    ax.axvline(err.mean(), color=C['red'], lw=1.8,
               label=f'误差均值 = {err.mean():.2f}')

    ax.set_xlabel('预测误差 = 预测 RUL - 真实 RUL', fontsize=12)
    ax.set_ylabel('样本数', fontsize=12)
    ax.set_title('STGNN 预测误差分布（FD001 测试集，真实 RUL 口径）',
                 fontsize=13, fontweight='bold')
    ax.legend(loc='upper right', fontsize=9, framealpha=0.9)
    ax.grid(True, alpha=0.3)

    ax.text(0.97, 0.96,
            f"RMSE = {rmse:.2f}\nNASA Score = {score:.1f}\n"
            f"误差均值 = {err.mean():+.2f}\n误差中位数 = {np.median(err):+.2f}\n"
            f"|误差| ≤ 10 占比 = {frac_small:.0f}%",
            transform=ax.transAxes, va='top', ha='right', fontsize=10.5,
            fontweight='bold', color=C['dark'],
            bbox=dict(boxstyle='round,pad=0.4', facecolor='white',
                      edgecolor='gray', alpha=0.92))
    # 注解：NASA 非对称评分主要惩罚“大幅度过晚预测”；误差均值轻微为正，
    # 但绝大多数样本集中在 0 附近、大误差样本少，故 NASA Score 仍很低。
    ax.annotate('误差均值轻微为正（略偏高估），来自少量样本；\n'
                'NASA Score 主要惩罚“大幅度过晚预测”，\n'
                '本模型误差集中、大误差样本少，故 Score 仍较低',
                xy=(0.03, 0.06), xycoords='axes fraction', fontsize=9,
                color=C['dark'],
                bbox=dict(boxstyle='round,pad=0.3', facecolor='#FFF8E1',
                          edgecolor=C['orange'], alpha=0.92))
    fig.tight_layout()
    out = os.path.join(FIG_DIR, 'newadd_A3.png')
    fig.savefig(out, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"  💾 已保存 → {out}")


# ============================================================
# 图 A4：预测误差随退化阶段（RUL 子域）的箱线图
# ============================================================
def plot_A4(model, edge_index):
    print("\n" + "=" * 60)
    print("  图 A4: 预测误差随退化阶段的箱线图")
    print("=" * 60)

    tdata = np.load(os.path.join(PROCESSED_DIR, 'FD001_test.npz'))
    X_test = tdata['X']
    true_rul = tdata['true_rul']   # 真实剩余寿命（原始 RUL）
    y_pred = predict_model(model, X_test, edge_index)
    err = y_pred - true_rul

    # 按真实 RUL 划分 6 个退化阶段（含 >125 的健康段，反映截断效应）
    stages = [(0, 25), (25, 50), (50, 75), (75, 100), (100, 125), (125, 300)]
    stage_labels = ['0-25\n临失效', '25-50', '50-75', '75-100', '100-125', '>125\n健康']
    data_by_stage = []
    for lo, hi in stages:
        mask = (true_rul >= lo) & (true_rul < hi)
        data_by_stage.append(err[mask])

    fig, ax = plt.subplots(figsize=(10.5, 6.4))
    bp = ax.boxplot(data_by_stage, tick_labels=stage_labels, patch_artist=True,
                    widths=0.55, showfliers=False,
                    medianprops=dict(color=C['red'], lw=2),
                    boxprops=dict(facecolor='#DDEBF7', edgecolor=C['blue'], lw=1.3),
                    whiskerprops=dict(color=C['blue']),
                    capprops=dict(color=C['blue']))
    # 叠加抖动散点
    for i, d in enumerate(data_by_stage, 1):
        x = i + np.random.uniform(-0.16, 0.16, size=len(d))
        ax.scatter(x, d, s=26, alpha=0.6, color=C['blue'],
                   edgecolors='white', linewidth=0.5, zorder=3)

    ax.axhline(0, color=C['dark'], lw=1.3, linestyle='--', alpha=0.8)
    ax.set_xlabel('退化阶段（真实 RUL 区间）', fontsize=12)
    ax.set_ylabel('预测误差 = 预测 RUL - 真实 RUL', fontsize=12)
    ax.set_title('STGNN 预测误差随退化阶段的变化（FD001 测试集，真实 RUL 口径）\n'
                 '临失效阶段误差最小；健康阶段（>125）负向偏差源于 RUL 截断（Rmax=125）',
                 fontsize=13, fontweight='bold')
    ax.grid(True, axis='y', alpha=0.3)

    # 角标标注各阶段中位数绝对误差
    maes = [f"{np.median(np.abs(d)):.1f}" for d in data_by_stage]
    ax.text(0.98, 0.97, '各阶段 |误差| 中位数：\n' + '  '.join(
        [f"{s.splitlines()[0]}: {m}" for s, m in zip(stage_labels, maes)]),
            transform=ax.transAxes, va='top', ha='right', fontsize=9.5,
            fontweight='bold', color=C['dark'],
            bbox=dict(boxstyle='round,pad=0.4', facecolor='white',
                      edgecolor='gray', alpha=0.92))
    fig.tight_layout()
    out = os.path.join(FIG_DIR, 'newadd_A4.png')
    fig.savefig(out, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"  💾 已保存 → {out}")


# ============================================================
# 主流程
# ============================================================
if __name__ == '__main__':
    print("=" * 60)
    print("  STGNN 结果展示图（A 类）")
    print("=" * 60)

    model = build_stgnn_v2()
    ckpt = torch.load(os.path.join(MODEL_DIR, 'stgnn_v2_best_FD001.pt'),
                      map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    print(f"  已加载 stgnn_v2_best_FD001.pt (Epoch {ckpt.get('epoch', '?')})")

    edge_index = load_edge_index('FD001')

    picks = plot_A1(model, edge_index)
    print(f"  A1 代表发动机: {picks}")

    plot_A2(model, edge_index)
    plot_A3(model, edge_index)
    plot_A4(model, edge_index)
    plot_A5(model, edge_index)

    print("\n🎉 A 类图表生成完毕！")
