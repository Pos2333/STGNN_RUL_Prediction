# -*- coding: utf-8 -*-
# ============================================================
# notebooks/plot_newadd_C.py —— 新增结果展示图（C 类：模型行为与可解释性）
# ------------------------------------------------------------
#   图 C3：单引擎“传感器退化 ↔ 预测”联动图（FD001 训练集）
#           双 y 轴：左轴 = 关键传感器（T30/P30/W31）归一化曲线，
#                    右轴 = 真实截断 RUL vs STGNN 预测 RUL，
#           展示“传感器退化 → RUL 递减”的对应关系。
#   图 C4：STGNN 特征空间单面板 t-SNE（FD001）
#           仅用 STGNN 自身提取的融合特征做 t-SNE，按 RUL 连续色带着色，
#           展示“退化阶段在特征空间中按寿命有序排列”（不与其他模型对比）。
# ------------------------------------------------------------
# 运行方式：
#   python notebooks/plot_newadd_C.py
# 输出：notebooks/figures/newadd_C3.png / newadd_C4.png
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
    NUM_SENSORS, BATCH_SIZE, RANDOM_SEED, WINDOW_SIZE, KEPT_SENSOR_NAMES,
    MSTCN_NUM_CHANNELS, MSTCN_KERNEL_SIZES, MSTCN_DROPOUT,
    GAT_HIDDEN_DIM, GAT_HEADS, GAT_DROPOUT,
    TRANSFORMER_D_MODEL, TRANSFORMER_NHEAD, TRANSFORMER_NUM_LAYERS,
    TRANSFORMER_DROPOUT, FC_HIDDEN_DIM,
)
from core_models.stgnn_full import STGNN
from utils.metrics import compute_rmse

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

# ============================================================
# 传感器物理名映射（KEPT_SENSOR_NAMES 中是 sensor_x 编号）
# 依据 C-MAPSS 官方定义：
#   T2=s1, T24=s2, T30=s3, T50=s4, P2=s5, P15=s6, P30=s7, Nf=s8, Nc=s9,
#   epr=s10, Ps30=s11, Phi=s12, NRf=s13, NRc=s14, BPR=s15, farB=s16,
#   htBleed=s17, Nf_dmd=s18, PCNfR_dmd=s19, W31=s20, W32=s21
# ============================================================
SENSOR_NUM2NAME = {
    'sensor_2': 'T24', 'sensor_3': 'T30', 'sensor_4': 'T50',
    'sensor_7': 'P30', 'sensor_8': 'Nf', 'sensor_9': 'Nc',
    'sensor_11': 'Ps30', 'sensor_12': 'Phi', 'sensor_13': 'NRf',
    'sensor_14': 'NRc', 'sensor_15': 'BPR', 'sensor_17': 'htBleed',
    'sensor_20': 'W31', 'sensor_21': 'W32',
}
# KEPT_SENSOR_NAMES 顺序对应的物理名（npz 中 X[:, :, 3+j] 是第 j 个传感器）
PHYS_NAMES = [SENSOR_NUM2NAME[s] for s in KEPT_SENSOR_NAMES]
print(f"保留传感器物理名（与 X 后 14 列一一对应）: {PHYS_NAMES}")


def phys_col(phys_name):
    """返回物理名传感器在 X[:, :, 3:] 中的列索引"""
    return PHYS_NAMES.index(phys_name)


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


def load_edge_index(subset='FD001'):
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


def rebuild_train_engine_windows(subset='FD001'):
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


# ============================================================
# 图 C3：单引擎“传感器退化 ↔ 预测”联动图
# ============================================================
def plot_C3(model, edge_index):
    print("\n" + "=" * 60)
    print("  图 C3: 单引擎传感器退化 ↔ 预测联动图")
    print("=" * 60)

    engine_data = rebuild_train_engine_windows('FD001')

    # 选取“传感器退化最明显”的发动机作为代表：
    # 以 T30（压气机出口温度）在寿命末段相对起始的变化幅度最大者为准
    def t30_delta(eng):
        x = eng['X'][:, -1, 3 + phys_col('T30')]
        return float(abs(x[-1] - x[0]))

    u = max(engine_data, key=lambda e: t30_delta(engine_data[e]))
    d = engine_data[u]
    print(f"  代表发动机: #{u}, 寿命 {d['life']} cycles, "
          f"T30 变化幅度 {t30_delta(d):.3f}")

    # 该发动机完整预测轨迹
    y_pred = predict_model(model, d['X'], edge_index)
    y_true = d['y']
    x = d['end_cycle']
    rmse = compute_rmse(y_pred, y_true)

    # 传感器曲线：每个窗口末端 cycle 的传感器值 = 该 cycle 的当前状态
    # 关键传感器: T30(压气机出口温度) / P30(压气机出口压力) / W31(冷却引气流量)
    key_sensors = [('T30', phys_col('T30'), C['red']),
                   ('P30', phys_col('P30'), C['green']),
                   ('W31', phys_col('W31'), C['orange'])]
    # X[:, -1, 3+col] 取窗口最后时间步的传感器值
    sensor_vals = {name: d['X'][:, -1, 3 + col] for name, col, _ in key_sensors}

    fig, ax1 = plt.subplots(figsize=(12, 6.4))

    # ---- 左轴：传感器归一化值 ----
    for name, _, color in key_sensors:
        ax1.plot(x, sensor_vals[name], color=color, lw=1.6, alpha=0.85,
                 label=f'{name}（传感器值）')
    ax1.set_xlabel('运行周期 Cycle', fontsize=12)
    ax1.set_ylabel('传感器归一化值（窗口末端）', fontsize=12, color=C['dark'])
    ax1.tick_params(axis='y', labelcolor=C['dark'])
    ax1.legend(loc='upper left', fontsize=9, framealpha=0.9)
    ax1.set_ylim(-1.05, 1.05)

    # ---- 右轴：RUL（真实 vs 预测）----
    ax2 = ax1.twinx()
    ax2.step(x, y_true, where='post', color=C['gray'], lw=1.8,
             linestyle='--', alpha=0.9, label='真实 RUL（截断）')
    ax2.plot(x, y_pred, color=C['blue'], lw=2.4, label='STGNN 预测 RUL')
    ax2.scatter(x[-1], 0, color=C['red'], s=70, zorder=5,
                edgecolors='white', linewidth=1.2)
    ax2.set_ylabel('剩余寿命 RUL', fontsize=12, color=C['blue'])
    ax2.tick_params(axis='y', labelcolor=C['blue'])
    ax2.set_ylim(-5, 125)
    ax2.legend(loc='upper right', fontsize=9, framealpha=0.9)

    ax1.set_title(f'发动机 #{u}：传感器退化与 RUL 预测联动（寿命 {d["life"]} cycles, '
                  f'RMSE = {rmse:.2f}）\n'
                  '温度/压力/冷却引气随退化变化，STGNN 预测随之递减',
                  fontsize=13, fontweight='bold', pad=12)
    fig.tight_layout()
    out = os.path.join(FIG_DIR, 'newadd_C3.png')
    fig.savefig(out, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"  💾 已保存 → {out}")


# ============================================================
# 图 C4：STGNN 特征空间单面板 t-SNE（按 RUL 着色）
# ============================================================
def plot_C4(model, edge_index, sample_size=1500):
    print("\n" + "=" * 60)
    print("  图 C4: STGNN 特征空间单面板 t-SNE")
    print("=" * 60)

    # ---- 训练特征（采样）+ 测试特征 ----
    train_data = np.load(os.path.join(PROCESSED_DIR, 'FD001_train.npz'))
    X_tr, y_tr = train_data['X'], train_data['y']

    n_s = min(sample_size, len(X_tr))
    si = np.random.choice(len(X_tr), n_s, replace=False)
    X_tr_s, y_tr_s = X_tr[si], y_tr[si]

    test_data = np.load(os.path.join(PROCESSED_DIR, 'FD001_test.npz'))
    X_te = test_data['X']
    y_te = np.clip(test_data['true_rul'], 0, 125)  # 与训练标签统一到 [0,125] 着色

    # 提取融合特征
    _, feat_tr = predict_model(model, X_tr_s, edge_index, return_feat=True)
    _, feat_te = predict_model(model, X_te, edge_index, return_feat=True)
    print(f"  特征维度: {feat_tr.shape[1]}, 训练样本 {len(feat_tr)}, 测试样本 {len(feat_te)}")

    # ---- t-SNE 降维 ----
    all_feat = np.concatenate([feat_tr, feat_te], axis=0)
    tsne = TSNE(n_components=2, perplexity=30, random_state=RANDOM_SEED,
                max_iter=1000).fit_transform(all_feat)
    tsne_tr = tsne[:len(feat_tr)]
    tsne_te = tsne[len(feat_tr):]

    # ---- 绘制单面板 ----
    fig, ax = plt.subplots(figsize=(10.5, 8))
    rul_cmap = plt.cm.viridis
    rul_norm = plt.Normalize(0, 125)

    sc1 = ax.scatter(tsne_tr[:, 0], tsne_tr[:, 1], c=y_tr_s, cmap=rul_cmap,
                     norm=rul_norm, s=26, alpha=0.6, marker='o',
                     edgecolors='none', label='训练样本')
    ax.scatter(tsne_te[:, 0], tsne_te[:, 1], c=y_te, cmap=rul_cmap,
               norm=rul_norm, s=60, alpha=0.95, marker='^',
               edgecolors='white', linewidth=0.8, label='测试样本')
    cbar = fig.colorbar(sc1, ax=ax, shrink=0.82)
    cbar.set_label('真实 RUL（截断至 125）', fontsize=11)

    ax.set_title('STGNN 融合特征空间的 t-SNE 可视化（FD001）\n'
                 '颜色由健康（黄）到失效（紫），退化阶段在特征空间有序排列',
                 fontsize=13, fontweight='bold', pad=12)
    ax.set_xlabel('t-SNE 维度 1')
    ax.set_ylabel('t-SNE 维度 2')
    ax.legend(loc='lower right', fontsize=9, framealpha=0.9)
    ax.grid(True, alpha=0.25)

    fig.tight_layout()
    out = os.path.join(FIG_DIR, 'newadd_C4.png')
    fig.savefig(out, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"  💾 已保存 → {out}")


# ============================================================
# 图 C2：注意力“枢纽传感器”分析
#   左/右：出度 / 入度注意力条形图（哪些传感器在信息传播中最关键）
#   网络图：节点大小 = 出度注意力，颜色 = 物理类别，边宽 = 注意力
# ============================================================
# 物理类别（用于网络图着色）
CATEGORY_OF = {}
for _n in ['T24', 'T30', 'T50']:
    CATEGORY_OF[_n] = '温度'
for _n in ['P30', 'Ps30']:
    CATEGORY_OF[_n] = '压力'
for _n in ['Nf', 'Nc', 'NRf', 'NRc']:
    CATEGORY_OF[_n] = '转速'
for _n in ['Phi']:
    CATEGORY_OF[_n] = '燃油'
for _n in ['BPR', 'htBleed', 'W31', 'W32']:
    CATEGORY_OF[_n] = '冷却/旁通'
CAT_COLORS = {'温度': '#D62728', '压力': '#1F77B4', '转速': '#2CA02C',
              '燃油': '#FF7F0E', '冷却/旁通': '#9467BD'}


def plot_C2(model, edge_index, max_batches=20):
    print("\n" + "=" * 60)
    print("  图 C2: 注意力枢纽传感器分析（出度 / 入度 / 网络图）")
    print("=" * 60)

    from notebooks.gat_attention_helper import extract_gat_attention_matrix

    # 构造测试 DataLoader（与 plot_ch5_gat_attention.py 一致）
    tdata = np.load(os.path.join(PROCESSED_DIR, 'FD001_test.npz'))
    X_test = tdata['X']
    y_dummy = torch.zeros(len(X_test), 1)
    loader = DataLoader(TensorDataset(torch.tensor(X_test, dtype=torch.float32),
                                      y_dummy), batch_size=BATCH_SIZE, shuffle=False)

    attn = extract_gat_attention_matrix(model, loader, edge_index, DEVICE,
                                        max_batches=max_batches)
    print(f"  注意力矩阵: {attn.shape}")

    # 排除自环（对角线），只统计传感器之间的信息传播
    np.fill_diagonal(attn, 0)
    out_deg = attn.sum(axis=1)   # 出度：作为“源”向邻居传播的注意力总和
    in_deg = attn.sum(axis=0)    # 入度：作为“目标”接收的注意力总和
    order = np.argsort(out_deg)  # 按出度排序（用于条形图）

    # ==================== 子图1：出度 / 入度条形图 ====================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    ypos = np.arange(14)
    ax1.barh(ypos, out_deg[order], color=[CAT_COLORS[CATEGORY_OF[PHYS_NAMES[i]]]
                                          for i in order], edgecolor='white')
    ax1.set_yticks(ypos)
    ax1.set_yticklabels([PHYS_NAMES[i] for i in order], fontsize=10)
    ax1.set_xlabel('出度注意力（作为信息源的传播强度）')
    ax1.set_title('出度：哪些传感器是“信息枢纽”', fontsize=12, fontweight='bold')
    for yi, i in zip(ypos, order):
        ax1.text(out_deg[i] + 0.002, yi, f'{out_deg[i]:.3f}', va='center',
                 fontsize=9)

    ax2.barh(ypos, in_deg[order], color='#5DADE2', edgecolor='white')
    ax2.set_yticks(ypos)
    ax2.set_yticklabels([PHYS_NAMES[i] for i in order], fontsize=10)
    ax2.set_xlabel('入度注意力（作为信息汇的接收强度）')
    ax2.set_title('入度：哪些传感器是“信息汇聚中心”', fontsize=12, fontweight='bold')
    for yi, i in zip(ypos, order):
        ax2.text(in_deg[i] + 0.002, yi, f'{in_deg[i]:.3f}', va='center',
                 fontsize=9)

    fig.suptitle('GAT 注意力“枢纽传感器”分析（FD001，排除自环）',
                 fontsize=14, fontweight='bold', y=1.02)
    fig.tight_layout()
    out = os.path.join(FIG_DIR, 'newadd_C2.png')
    fig.savefig(out, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"  💾 已保存 → {out}")

    # ==================== 子图2：注意力网络图 ====================
    try:
        import networkx as nx
    except ImportError:
        print("  ⚠️ 未安装 networkx，跳过网络图。")
        return

    G = nx.DiGraph()
    for i, name in enumerate(PHYS_NAMES):
        G.add_node(i, name=name)
    for i in range(14):
        for j in range(14):
            if attn[i, j] > 0:
                G.add_edge(i, j, weight=float(attn[i, j]))

    fig, ax = plt.subplots(figsize=(11.5, 10))
    pos = nx.spring_layout(G, seed=RANDOM_SEED, k=0.9, iterations=120)

    # 边宽度按注意力归一化
    w = np.array([G[u][v]['weight'] for u, v in G.edges()])
    w_norm = 0.5 + 4.5 * (w - w.min()) / (w.max() - w.min() + 1e-9)

    nx.draw_networkx_edges(G, pos, ax=ax, arrows=True, arrowstyle='->',
                           arrowsize=11, width=w_norm, alpha=0.45,
                           edge_color='#9E9E9E', connectionstyle='arc3,rad=0.08')
    # 节点大小 = 出度注意力
    node_sizes = 300 + 3500 * (out_deg - out_deg.min()) / (out_deg.max() - out_deg.min() + 1e-9)
    node_colors = [CAT_COLORS[CATEGORY_OF[PHYS_NAMES[i]]] for i in range(14)]
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=node_sizes,
                           node_color=node_colors, edgecolors='white',
                           linewidths=1.8, alpha=0.92)
    nx.draw_networkx_labels(G, pos, ax=ax,
                            labels={i: PHYS_NAMES[i] for i in range(14)},
                            font_size=10, font_family='SimHei')

    # 图例（物理类别）
    handles = [plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=c,
                          markersize=11, label=k)
               for k, c in CAT_COLORS.items()]
    ax.legend(handles=handles, loc='lower left', fontsize=9, framealpha=0.9,
              title='传感器类别')
    ax.set_title('GAT 传感器注意力网络（FD001）\n'
                 '节点大小 = 出度注意力，边宽 = 注意力强度，箭头 = 信息传播方向',
                 fontsize=13, fontweight='bold', pad=12)
    ax.axis('off')
    fig.tight_layout()
    out2 = os.path.join(FIG_DIR, 'newadd_C2b.png')
    fig.savefig(out2, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"  💾 已保存 → {out2}")


# ============================================================
# 主流程
# ============================================================
if __name__ == '__main__':
    print("=" * 60)
    print("  STGNN 结果展示图（C 类）")
    print("=" * 60)

    model = build_stgnn_v2()
    ckpt = torch.load(os.path.join(MODEL_DIR, 'stgnn_v2_best_FD001.pt'),
                      map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    print(f"  已加载 stgnn_v2_best_FD001.pt (Epoch {ckpt.get('epoch', '?')})")

    edge_index = load_edge_index('FD001')

    plot_C2(model, edge_index)
    plot_C3(model, edge_index)
    plot_C4(model, edge_index)

    print("\n🎉 C 类图表生成完毕！")
