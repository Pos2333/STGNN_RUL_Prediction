# -*- coding: utf-8 -*-
# ============================================================
# notebooks/plot_newadd_D.py —— 新增结果展示图（D 类：跨工况迁移结果）
# ------------------------------------------------------------
#   图 D1：迁移模型在目标域的代表发动机退化预测轨迹
#           分别用 FD001→FD002/003/004 的 LMMD 迁移模型，
#           在目标域训练集上绘制“真实截断 RUL vs 预测 RUL”轨迹。
#   图 D2：多工况成绩汇总（STGNN 在 FD001 及迁移后的 FD002/003/004）
#           重新评估 4 个模型的 RMSE 与 NASA Score，绘制“纯自身成绩单”。
#   图 D3：LMMD 子域对齐（单模型）t-SNE
#           仅用 LMMD 迁移模型（FD001→FD002）的源/目标特征做 t-SNE，
#           展示“目标域退化阶段在特征空间有序对齐（保序）”，无对比。
# ------------------------------------------------------------
# 运行方式：
#   python notebooks/plot_newadd_D.py
# 输出：notebooks/figures/newadd_D1.png / newadd_D2.png / newadd_D3.png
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
from sklearn.manifold import TSNE
from matplotlib.patches import Ellipse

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

torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"设备: {DEVICE}")

FIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figures')
os.makedirs(FIG_DIR, exist_ok=True)
PROCESSED_DIR = os.path.join(PROJ_ROOT, 'data', 'processed')
RAW_DIR = os.path.join(PROJ_ROOT, 'data', 'raw')
MODEL_DIR = os.path.join(PROJ_ROOT, 'saved_models')

C = {'blue': '#1F77B4', 'red': '#D62728', 'green': '#2CA02C',
     'orange': '#FF7F0E', 'purple': '#9467BD', 'dark': '#2C3E50', 'gray': '#7F8C8D'}

# RUL 子域颜色（由低到高，对应临失效→健康）
RUL_BINS = [(0, 25), (25, 50), (50, 75), (75, 100), (100, 125)]
RUL_BIN_COLORS = ['#440154', '#3B528B', '#21918C', '#5EC962', '#FDE725']
RUL_BIN_LABELS = ['0-25', '25-50', '50-75', '75-100', '100-125']


# ============================================================
# 模型与推理
# ============================================================
def build_stgnn_v2():
    return STGNN(
        num_sensors=NUM_SENSORS, num_op_settings=3,
        mstcn_channels=MSTCN_NUM_CHANNELS, mstcn_kernels=MSTCN_KERNEL_SIZES,
        mstcn_dropout=MSTCN_DROPOUT,
        gat_hidden=GAT_HIDDEN_DIM, gat_heads=GAT_HEADS, gat_dropout=GAT_DROPOUT,
        trans_d_model=TRANSFORMER_D_MODEL, trans_nhead=TRANSFORMER_NHEAD,
        trans_num_layers=TRANSFORMER_NUM_LAYERS, trans_dropout=TRANSFORMER_DROPOUT,
        use_mstcn=True, use_gat=True, use_transformer=False, fc_hidden=FC_HIDDEN_DIM
    ).to(DEVICE)


def load_edge_index(subset):
    graph = torch.load(os.path.join(PROCESSED_DIR, f'{subset}_train_graph.pt'),
                       weights_only=False)
    return graph['edge_index']


def predict_model(model, X, edge_index, return_feat=False):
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


def rebuild_train_engine_windows(subset):
    """同 plot_newadd_A.py：把训练滑窗样本切分为逐发动机序列"""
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
        unit_cycles = cycles[mask]
        result[u] = {
            'X': X[ptr:ptr + n_win],
            'y': y[ptr:ptr + n_win],
            'end_cycle': unit_cycles[WINDOW_SIZE - 1:],
            'life': life,
        }
        ptr += n_win
    assert ptr == len(X), f"切分不匹配: {ptr} != {len(X)}"
    return result


def load_model(model_path):
    model = build_stgnn_v2()
    ckpt = torch.load(os.path.join(MODEL_DIR, model_path),
                      map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    return model


# ============================================================
# 图 D1：迁移模型在目标域的代表发动机退化预测轨迹
# ============================================================
def plot_D1(targets=('FD002', 'FD003', 'FD004')):
    print("\n" + "=" * 60)
    print("  图 D1: 迁移模型在目标域的代表发动机轨迹")
    print("=" * 60)

    fig, axes = plt.subplots(1, len(targets), figsize=(18, 5.2), sharey=True)

    for ax, tgt in zip(axes, targets):
        model = load_model(f'transfer_v2_best_{tgt}.pt')
        edge_index = load_edge_index(tgt)

        engine_data = rebuild_train_engine_windows(tgt)
        lifes = sorted(engine_data.items(), key=lambda kv: kv[1]['life'])
        u = lifes[len(lifes) // 2][0]   # 寿命中位数发动机
        d = engine_data[u]

        y_pred = predict_model(model, d['X'], edge_index)
        y_true = d['y']
        x = d['end_cycle']
        rmse = compute_rmse(y_pred, y_true)

        ax.step(x, y_true, where='post', color=C['dark'], lw=1.8,
                linestyle='--', alpha=0.85, label='真实 RUL（截断）')
        ax.plot(x, y_pred, color=C['blue'], lw=2.2, label='LMMD 迁移预测 RUL')
        ax.scatter(x[-1], 0, color=C['red'], s=70, zorder=5,
                   edgecolors='white', linewidth=1.2)
        ax.set_title(f"FD001 → {tgt}  ·  Engine #{u}\n寿命 {d['life']} cycles, "
                     f"RMSE = {rmse:.2f}", fontsize=12, fontweight='bold', pad=8)
        ax.set_xlabel('运行周期 Cycle')
        ax.set_ylim(-5, 125)
        ax.grid(True, alpha=0.3)
        ax.legend(loc='upper right', fontsize=9, framealpha=0.9)

    axes[0].set_ylabel('剩余寿命 RUL')
    fig.suptitle('LMMD 迁移模型在目标域的退化预测轨迹',
                 fontsize=14, fontweight='bold', y=1.03)
    fig.tight_layout()
    out = os.path.join(FIG_DIR, 'newadd_D1.png')
    fig.savefig(out, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"  💾 已保存 → {out}")


# ============================================================
# 图 D2：多工况成绩汇总（纯自身成绩单）
# ============================================================
def plot_D2():
    print("\n" + "=" * 60)
    print("  图 D2: 多工况成绩汇总（RMSE / NASA Score）")
    print("=" * 60)

    # 4 个“自身”模型及其对应的测试集
    setups = [
        ('FD001', 'stgnn_v2_best_FD001.pt'),
        ('FD002', 'transfer_v2_best_FD002.pt'),
        ('FD003', 'transfer_v2_best_FD003.pt'),
        ('FD004', 'transfer_v2_best_FD004.pt'),
    ]
    labels, rmses, scores = [], [], []
    for subset, path in setups:
        model = load_model(path)
        edge_index = load_edge_index(subset)
        tdata = np.load(os.path.join(PROCESSED_DIR, f'{subset}_test.npz'))
        X_te = tdata['X']
        # 注意：与论文评估一致，使用截断标签 y（与 X 行数一致，避免部分发动机
        # 寿命 < 窗口被跳过导致 true_rul 与 X 行数不一致的问题）
        y_te = tdata['y']
        y_pred = predict_model(model, X_te, edge_index)
        rmse = compute_rmse(y_pred, y_te)
        score = compute_nasa_score(y_pred, y_te)
        labels.append(subset)
        rmses.append(rmse)
        scores.append(score)
        print(f"  {subset}: 样本={len(y_te)}, RMSE={rmse:.2f}, NASA Score={score:.2f}")

    # ---- 热力图版成绩单：列 = 工况，行 = 指标 ----
    rmse_arr = np.array(rmses).reshape(1, -1)
    score_log = np.log10(np.array(scores)).reshape(1, -1)   # 对数色阶（量级差异大）
    score_annot = np.array([[f'{s:,.0f}' for s in scores]])  # 格子内标注原始 Score

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4.0))
    # 左：RMSE 热力图
    sns.heatmap(rmse_arr, annot=True, fmt='.2f', cmap='RdYlGn_r',
                linewidths=2, linecolor='white',
                xticklabels=labels, yticklabels=['RMSE'],
                cbar_kws={'label': 'RMSE ↓（越小越好）', 'shrink': 0.85},
                annot_kws={'fontsize': 13, 'fontweight': 'bold'}, ax=ax1)
    ax1.set_title('RMSE', fontsize=13, fontweight='bold')
    # 右：NASA Score 热力图（对数色阶，格子内为原始值）
    sns.heatmap(score_log, annot=score_annot, fmt='', cmap='RdYlGn_r',
                linewidths=2, linecolor='white',
                xticklabels=labels, yticklabels=['log10(Score)'],
                cbar_kws={'label': 'log10(NASA Score) ↓（越小越好）', 'shrink': 0.85},
                annot_kws={'fontsize': 13, 'fontweight': 'bold'}, ax=ax2)
    ax2.set_title('NASA Score（对数）', fontsize=13, fontweight='bold')

    fig.suptitle('STGNN 跨工况预测性能（FD001 单工况 + LMMD 迁移至多工况）',
                 fontsize=14, fontweight='bold', y=1.10)
    fig.tight_layout()
    out = os.path.join(FIG_DIR, 'newadd_D2.png')
    fig.savefig(out, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"  💾 已保存 → {out}")
    return dict(zip(labels, rmses)), dict(zip(labels, scores))


# ============================================================
# 图 D3：LMMD 子域对齐（单模型）t-SNE
# ============================================================
def draw_subdomain_ellipses(ax, pts, y_vals, colors, labels):
    """在散点图上绘制 RUL 子域椭圆（目标域）"""
    for (lo, hi), ec, el in zip(RUL_BINS, colors, labels):
        mask = (y_vals >= lo) & (y_vals < hi)
        p = pts[mask]
        if len(p) > 5:
            try:
                mu = p.mean(axis=0)
                cov = np.cov(p.T)
                eigval, eigvec = np.linalg.eigh(cov)
                angle = np.degrees(np.arctan2(eigvec[1, 0], eigvec[0, 0]))
                w = 2 * np.sqrt(max(eigval[0], 0.01)) * 1.5
                h = 2 * np.sqrt(max(eigval[1], 0.01)) * 1.5
                ax.add_patch(Ellipse(mu, w, h, angle=angle, facecolor=ec,
                                     edgecolor=ec, alpha=0.16, linewidth=1.5))
                ax.text(mu[0], mu[1], el, ha='center', va='center', fontsize=7,
                        fontweight='bold', color=ec)
            except Exception:
                pass


def plot_D3(source='FD001', target='FD002', sample_size=1500):
    print("\n" + "=" * 60)
    print(f"  图 D3: LMMD 子域对齐（单模型）t-SNE  {source} → {target}")
    print("=" * 60)

    model = load_model(f'transfer_v2_best_{target}.pt')
    src_edge = load_edge_index(source)
    tgt_edge = load_edge_index(target)

    # 源域/目标域训练样本采样
    def sample_features(subset, edge, n):
        data = np.load(os.path.join(PROCESSED_DIR, f'{subset}_train.npz'))
        X, y = data['X'], data['y']
        idx = np.random.choice(len(X), min(n, len(X)), replace=False)
        _, feat = predict_model(model, X[idx], edge, return_feat=True)
        return feat, y[idx]

    feat_s, y_s = sample_features(source, src_edge, sample_size)
    feat_t, y_t = sample_features(target, tgt_edge, sample_size)
    print(f"  源域特征 {feat_s.shape}, 目标域特征 {feat_t.shape}")

    all_feat = np.concatenate([feat_s, feat_t], axis=0)
    tsne = TSNE(n_components=2, perplexity=30, random_state=RANDOM_SEED,
                max_iter=1000).fit_transform(all_feat)
    tsne_s = tsne[:len(feat_s)]
    tsne_t = tsne[len(feat_s):]

    fig, ax = plt.subplots(figsize=(11, 8.5))
    # 源域：浅灰点
    ax.scatter(tsne_s[:, 0], tsne_s[:, 1], c='#B0BEC5', alpha=0.45, s=22,
               marker='o', edgecolors='none', label=f'源域 {source}')
    # 目标域：按截断 RUL 连续色带着色
    sc = ax.scatter(tsne_t[:, 0], tsne_t[:, 1], c=y_t, cmap=plt.cm.viridis,
                    norm=plt.Normalize(0, 125), s=30, alpha=0.85, marker='^',
                    edgecolors='white', linewidth=0.5, label=f'目标域 {target}')
    # 目标域 RUL 子域椭圆（展示保序）
    draw_subdomain_ellipses(ax, tsne_t, y_t, RUL_BIN_COLORS, RUL_BIN_LABELS)

    cbar = fig.colorbar(sc, ax=ax, shrink=0.85)
    cbar.set_label('目标域真实 RUL（截断至 125）', fontsize=11)

    ax.set_title(f'LMMD 子域对齐后的特征空间（{source} → {target}）\n'
                 '目标域按退化阶段（0-25 → 100-125）有序排列，实现“子域保序”',
                 fontsize=13, fontweight='bold', pad=12)
    ax.set_xlabel('t-SNE 维度 1')
    ax.set_ylabel('t-SNE 维度 2')
    ax.legend(loc='lower right', fontsize=9, framealpha=0.9)
    ax.grid(True, alpha=0.25)

    fig.tight_layout()
    out = os.path.join(FIG_DIR, 'newadd_D3.png')
    fig.savefig(out, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"  💾 已保存 → {out}")


# ============================================================
# 主流程
# ============================================================
if __name__ == '__main__':
    print("=" * 60)
    print("  STGNN 结果展示图（D 类：跨工况迁移结果）")
    print("=" * 60)

    plot_D1()
    plot_D2()
    plot_D3()

    print("\n🎉 D 类图表生成完毕！")
