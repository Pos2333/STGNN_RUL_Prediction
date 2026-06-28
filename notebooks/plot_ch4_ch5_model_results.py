# ============================================================
# plot_ch4_ch5_model_results.py
# 第4~5章 模型结果可视化 —— t-SNE & 预测散点图
# 风格: seaborn Nature 期刊学术风格 + 中文标注
# ============================================================
import os, sys
import matplotlib
matplotlib.use('Agg')
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import torch
from torch.utils.data import TensorDataset, DataLoader
import seaborn as sns
from sklearn.manifold import TSNE

# === Seaborn 学术风格 ===
sns.set_theme(style='whitegrid', context='paper', font_scale=1.1,
              rc={'axes.edgecolor':'0.15','grid.alpha':0.2,
                  'figure.facecolor':'white','axes.facecolor':'#fafafa'})
plt.rcParams['font.sans-serif'] = ['SimHei','Microsoft YaHei','DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# === 项目路径 ===
PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJ_ROOT)
from configs.config import (NUM_FEATURES,NUM_SENSORS,BATCH_SIZE,RANDOM_SEED,
    MSTCN_NUM_CHANNELS,MSTCN_KERNEL_SIZES,MSTCN_DROPOUT,
    GAT_HIDDEN_DIM,GAT_HEADS,GAT_DROPOUT,
    TRANSFORMER_D_MODEL,TRANSFORMER_NHEAD,TRANSFORMER_NUM_LAYERS,TRANSFORMER_DROPOUT,FC_HIDDEN_DIM)
from core_models.stgnn_full import STGNN
from core_models.base_models import BasicLSTM
from utils.metrics import compute_rmse, compute_nasa_score

np.random.seed(RANDOM_SEED); torch.manual_seed(RANDOM_SEED)
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"设备: {DEVICE}")

FIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figures')
os.makedirs(FIG_DIR, exist_ok=True)

# ⚙️ 采样开关
USE_SAMPLING = True; SAMPLE_SIZE = 2000
print(f"采样开关: {USE_SAMPLING}, 采样量: {SAMPLE_SIZE}")

PROCESSED_DIR = os.path.join(PROJ_ROOT,'data','processed')
MODEL_DIR = os.path.join(PROJ_ROOT,'saved_models')

# Nature 配色
C = {'blue':'#1F77B4','red':'#D62728','green':'#2CA02C','orange':'#FF7F0E',
     'purple':'#9467BD','teal':'#17BECF','dark':'#2C3E50','gray':'#7F8C8D'}

# === 工具函数 ===
def load_test_data(subset='FD001'):
    X = np.load(os.path.join(PROCESSED_DIR,f'{subset}_test.npz'))['X']
    y = np.load(os.path.join(PROCESSED_DIR,f'{subset}_test.npz'))['y']
    ei = torch.load(os.path.join(PROCESSED_DIR,f'{subset}_train_graph.pt'),weights_only=False)['edge_index']
    print(f"  {subset}: {len(X)} 样本, y∈[{y.min():.0f},{y.max():.0f}]")
    return X, y, ei

def predict_stgnn(model, X, edge_index, return_features=False):
    edge_index = edge_index.to(DEVICE)
    loader = DataLoader(TensorDataset(torch.tensor(X,dtype=torch.float32)),batch_size=BATCH_SIZE,shuffle=False)
    model.eval(); preds,feats = [],[]
    with torch.no_grad():
        for (Xb,) in loader:
            Xb = Xb.to(DEVICE)
            if return_features:
                p,f = model(Xb, edge_index, return_feat=True); feats.append(f.cpu().numpy())
            else:
                p = model(Xb, edge_index, return_feat=False)
            preds.append(p.cpu().numpy())
    if return_features: return np.concatenate(preds),np.concatenate(feats)
    return np.concatenate(preds)

def predict_lstm(model, X):
    loader = DataLoader(TensorDataset(torch.tensor(X,dtype=torch.float32)),batch_size=BATCH_SIZE,shuffle=False)
    model.eval(); preds = []
    with torch.no_grad():
        for (Xb,) in loader: preds.append(model(Xb.to(DEVICE)).cpu().numpy())
    return np.concatenate(preds)

def build_stgnn_v2():
    return STGNN(num_sensors=NUM_SENSORS,num_op_settings=3,
        mstcn_channels=MSTCN_NUM_CHANNELS,mstcn_kernels=MSTCN_KERNEL_SIZES,mstcn_dropout=MSTCN_DROPOUT,
        gat_hidden=GAT_HIDDEN_DIM,gat_heads=GAT_HEADS,gat_dropout=GAT_DROPOUT,
        trans_d_model=TRANSFORMER_D_MODEL,trans_nhead=TRANSFORMER_NHEAD,trans_num_layers=TRANSFORMER_NUM_LAYERS,
        trans_dropout=TRANSFORMER_DROPOUT,use_mstcn=True,use_gat=True,use_transformer=False,fc_hidden=FC_HIDDEN_DIM).to(DEVICE)

# === 加载数据 ===
print("\n--- 加载数据 ---")
X_fd001,y_fd001,edge_fd001 = load_test_data('FD001')
X_fd002,y_fd002,edge_fd002 = load_test_data('FD002')

# ======================== 图7: t-SNE 特征可视化 ========================
print("\n"+"="*60)
print("  图7: t-SNE 特征可视化")
print("="*60)

if USE_SAMPLING:
    src_idx = np.random.choice(len(X_fd001),min(SAMPLE_SIZE//2,len(X_fd001)),replace=False)
    tgt_idx = np.random.choice(len(X_fd002),min(SAMPLE_SIZE//2,len(X_fd002)),replace=False)
    X_s,y_s = X_fd001[src_idx],y_fd001[src_idx]; X_t,y_t = X_fd002[tgt_idx],y_fd002[tgt_idx]
    print(f"采样: 源域={len(X_s)}, 目标域={len(X_t)}")
else:
    X_s,y_s,X_t,y_t = X_fd001,y_fd001,X_fd002,y_fd002

# 无迁移模型
print("加载无迁移基线模型...")
m_no = build_stgnn_v2()
m_no.load_state_dict(torch.load(os.path.join(MODEL_DIR,'stgnn_v2_best_FD001.pt'),map_location=DEVICE,weights_only=False)['model_state_dict'])
_,fs_no = predict_stgnn(m_no,X_s,edge_fd001,return_features=True)
_,ft_no = predict_stgnn(m_no,X_t,edge_fd002,return_features=True)

# 迁移模型
print("加载 LMMD 迁移模型...")
m_tr = build_stgnn_v2()
m_tr.load_state_dict(torch.load(os.path.join(MODEL_DIR,'transfer_v2_best_FD002.pt'),map_location=DEVICE,weights_only=False)['model_state_dict'])
_,fs_tr = predict_stgnn(m_tr,X_s,edge_fd001,return_features=True)
_,ft_tr = predict_stgnn(m_tr,X_t,edge_fd002,return_features=True)

# t-SNE
print("运行 t-SNE 降维...")
all_f = np.concatenate([fs_no,ft_no,fs_tr,ft_tr], axis=0)
tsne_out = TSNE(n_components=2,perplexity=30,random_state=RANDOM_SEED,max_iter=1000).fit_transform(all_f)
n1,n2,n3,n4 = len(fs_no),len(ft_no),len(fs_tr),len(ft_tr)
tsne_sn,tsne_tn = tsne_out[:n1],tsne_out[n1:n1+n2]
tsne_st,tsne_tt = tsne_out[n1+n2:n1+n2+n3],tsne_out[n1+n2+n3:]

# 绘图
fig,(ax1,ax2) = plt.subplots(1,2,figsize=(18,7.5))
for ax,ssrc,stgt,title,color in [
    (ax1,tsne_sn,tsne_tn,'迁移前 — 源域与目标域分布分离',C['red']),
    (ax2,tsne_st,tsne_tt,'LMMD 迁移后 — 源域与目标域对齐',C['green'])]:
    ax.scatter(ssrc[:,0],ssrc[:,1],c=C['blue'],alpha=0.5,s=22,edgecolors='none',label='源域 (FD001)')
    ax.scatter(stgt[:,0],stgt[:,1],c=C['red'],alpha=0.5,s=22,marker='^',edgecolors='none',label='目标域 (FD002)')
    sc,tc = ssrc.mean(axis=0),stgt.mean(axis=0)
    ax.scatter(*sc,c=C['blue'],s=220,marker='X',edgecolors='white',linewidth=2,zorder=10)
    ax.scatter(*tc,c=C['red'],s=220,marker='X',edgecolors='white',linewidth=2,zorder=10)
    d = np.linalg.norm(sc-tc)
    ax.annotate('',xy=tc,xytext=sc,arrowprops=dict(arrowstyle='->',color=C['gray'],lw=1.5,linestyle='--'))
    ax.text((sc[0]+tc[0])/2,(sc[1]+tc[1])/2+1.8,f'质心距离: {d:.1f}',ha='center',fontsize=10,fontweight='bold',color=C['dark'])
    ax.set_title(title,fontsize=13,fontweight='bold',color=color,pad=12)
    ax.legend(loc='upper right',fontsize=9.5,framealpha=0.85)
    ax.set_xlabel('t-SNE 维度 1',fontsize=11); ax.set_ylabel('t-SNE 维度 2',fontsize=11)

fig.suptitle('融合特征 t-SNE 可视化 (FD001 → FD002 跨工况迁移)',fontsize=15,fontweight='bold',y=1.02)
plt.tight_layout()
fig.savefig(os.path.join(FIG_DIR,'ch5_tsne_transfer.png'),dpi=300,bbox_inches='tight',facecolor='white')
plt.close(fig)
print("图7 已保存: ch5_tsne_transfer.png")

# ======================== 图8: 预测 vs 真实 RUL 散点图 ========================
print("\n"+"="*60)
print("  图8: 预测 vs 真实 RUL 散点图")
print("="*60)

# LSTM
lstm = BasicLSTM(input_dim=NUM_FEATURES,hidden_dim=128,num_layers=3,dropout=0.3).to(DEVICE)
lstm.load_state_dict(torch.load(os.path.join(MODEL_DIR,'lstm_best_FD001.pt'),map_location=DEVICE,weights_only=False)['model_state_dict'])
lp = predict_lstm(lstm,X_fd001)
lr,ls,lp_count = compute_rmse(lp,y_fd001),compute_nasa_score(lp,y_fd001),sum(p.numel() for p in lstm.parameters())

# STGNN
stgnn = build_stgnn_v2()
stgnn.load_state_dict(torch.load(os.path.join(MODEL_DIR,'stgnn_v2_best_FD001.pt'),map_location=DEVICE,weights_only=False)['model_state_dict'])
sp = predict_stgnn(stgnn,X_fd001,edge_fd001)
sr,ss,sp_count = compute_rmse(sp,y_fd001),compute_nasa_score(sp,y_fd001),sum(p.numel() for p in stgnn.parameters())

print(f"LSTM:   均方根误差={lr:.2f},  NASA评分={ls:.1f},  参数量={lp_count:,}")
print(f"STGNN:  均方根误差={sr:.2f},  NASA评分={ss:.1f},  参数量={sp_count:,}")
print(f"RMSE 改善: {(lr-sr)/lr*100:.1f}%")

# 绘图
fig,(ax1,ax2) = plt.subplots(1,2,figsize=(18,7.5))
max_rul = max(y_fd001.max(),lp.max(),sp.max())*1.05

for ax,preds,name,rmse,score,params,color in [
    (ax1,lp,'BasicLSTM',lr,ls,lp_count,C['red']),
    (ax2,sp,'STGNN (MSTCN + GAT)',sr,ss,sp_count,C['blue'])]:
    ax.scatter(y_fd001.flatten(),preds.flatten(),c=color,alpha=0.4,s=28,edgecolors='none')
    ax.plot([0,max_rul],[0,max_rul],'k--',linewidth=2,alpha=0.7,label='理想预测 $\\hat{y}=y$')
    ax.fill_between([0,max_rul],[0,max_rul],[-20,max_rul-20],alpha=0.04,color=color)
    ax.fill_between([0,max_rul],[20,max_rul+20],[0,max_rul],alpha=0.04,color=color)
    ax.set_xlim(-2,max_rul); ax.set_ylim(-2,max_rul); ax.set_aspect('equal')
    ax.set_xlabel('真实剩余寿命 (运行周期)',fontsize=11,fontweight='bold')
    ax.set_ylabel('预测剩余寿命 (运行周期)',fontsize=11,fontweight='bold')
    ax.text(0.97,0.08,
            f'均方根误差 = {rmse:.2f}\nNASA 评分 = {score:.1f}\n参数量 = {params:,}',
            transform=ax.transAxes,fontsize=9.5,verticalalignment='bottom',horizontalalignment='right',
            bbox=dict(boxstyle='round,pad=0.5',facecolor='white',edgecolor=color,alpha=0.9,linewidth=2))
    ax.set_title(name,fontsize=14,fontweight='bold',color=color,pad=10)
    ax.legend(loc='lower right',fontsize=9.5,framealpha=0.85)

fig.suptitle('RUL 预测值与真实值对比 (FD001 测试集)',fontsize=16,fontweight='bold',y=1.02)
plt.tight_layout()
fig.savefig(os.path.join(FIG_DIR,'ch5_pred_vs_true_scatter.png'),dpi=300,bbox_inches='tight',facecolor='white')
plt.close(fig)
print("图8 已保存: ch5_pred_vs_true_scatter.png")

print("\n[完成] 全部图表完成!")
