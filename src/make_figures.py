# -*- coding: utf-8 -*-
"""
Vẽ các hình của Mục 5 từ results/results.json (không chạy lại thí nghiệm).
Mã được viết mới cho đề tài, dùng thư viện matplotlib.  Chạy:  python src/make_figures.py
Hình ghi vào thư mục figs/.
"""
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
import json,numpy as np,matplotlib
matplotlib.use('Agg');import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
o=json.load(open(ROOT/'results/results.json'))
# Các mức nhiễu p của thí nghiệm E3 và màu/nhãn của ba phương pháp được so sánh
PS=[0,0.1,0.3,0.5,0.7,1.0];C={'WL0':'#1F6FB5','WL1':'#E8A317','C-SG-OR':'#C0392B'};LB={'WL0':'WL-Merge (λ = 0)','WL1':'Gộp đều (λ = 1)','C-SG-OR':'C-SG-OR'}
# Lấy chuỗi giá trị (theo p) của phương pháp `key` khi lớp k bị nhiễu; i=0: trung bình, i=1: độ lệch chuẩn
def e3(dn,k,key,i=0): return [o[dn]['E3'][f'{k}_{p}'][key][i] for p in PS]
# Hình E3 trên Lazega: NMI với nhãn văn phòng theo mức nhiễu p, mỗi ô là một lớp bị nhiễu (e3_lazega.png)
fig,ax=plt.subplots(1,3,figsize=(10,3.2),sharey=True)
for k in range(3):
    for m in C: ax[k].plot(PS,e3('Lazega',k,m),'-o',ms=4,color=C[m],label=LB[m])
    ax[k].set_title('Lớp bị nhiễu: '+o['Lazega']['layer_names'][k]);ax[k].set_xlabel('Tỉ lệ cạnh bị thay p')
ax[0].set_ylabel('NMI với nhãn văn phòng');ax[0].legend(frameon=False,fontsize=8,loc='lower left');plt.tight_layout();plt.savefig(str(ROOT/'figs/e3_lazega.png'),dpi=200);plt.close()
# Hình E3 trên AUCS: NMI so với kết quả của chính phương pháp trên dữ liệu sạch (e3_aucs.png)
fig,ax=plt.subplots(1,5,figsize=(12,3),sharey=True)
for k in range(5):
    for m in C: ax[k].plot(PS,e3('AUCS',k,m),'-o',ms=3,color=C[m],label=LB[m])
    ax[k].set_title(o['AUCS']['layer_names'][k],fontsize=10);ax[k].set_xlabel('p')
ax[0].set_ylabel('NMI với kết quả chưa nhiễu');ax[0].legend(frameon=False,fontsize=7,loc='lower left');plt.tight_layout();plt.savefig(str(ROOT/'figs/e3_aucs.png'),dpi=200);plt.close()
# Hình trọng số w_l của lớp bị nhiễu theo p; đường đứt = 1/K (gộp đều) (wnoisy.png)
fig,ax=plt.subplots(1,2,figsize=(9,3.2))
for a,dn in zip(ax,('Lazega','AUCS')):
    K=len(o[dn]['layer_names'])
    for k in range(K): a.plot(PS,e3(dn,k,'w_noisy'),'-o',ms=3,label=o[dn]['layer_names'][k])
    a.axhline(1/K,color='gray',ls='--',lw=1);a.set_title(dn);a.set_xlabel('Tỉ lệ cạnh bị thay p');a.legend(frameon=False,fontsize=8)
ax[0].set_ylabel('Trọng số $w_l$ của lớp bị nhiễu');plt.tight_layout();plt.savefig(str(ROOT/'figs/wnoisy.png'),dpi=200);plt.close()
# Hình E5: q_l, a_l, u_l của từng lớp (e5.png)
fig,ax=plt.subplots(1,2,figsize=(10,3.2))
for a,dn in zip(ax,('Lazega','AUCS')):
    n=o[dn]['layer_names'];x=np.arange(len(n));w=0.27
    a.bar(x-w,o[dn]['E5']['q'],w,label='$q_l$',color='#1F6FB5');a.bar(x,o[dn]['E5']['a'],w,label='$a_l$',color='#E8A317');a.bar(x+w,o[dn]['E5']['u'],w,label='$u_l = q_l a_l$',color='#C0392B')
    a.set_xticks(x);a.set_xticklabels(n);a.set_title(dn);a.legend(frameon=False,fontsize=8)
plt.tight_layout();plt.savefig(str(ROOT/'figs/e5.png'),dpi=200);plt.close()
# Hình E2: ảnh hưởng của lambda; Lazega (NMI hai nhãn) và AUCS (Q̄) (e2.png)
L=[0,0.2,0.5,1];fig,ax=plt.subplots(1,2,figsize=(9,3.2))
for g,c in (('office','#1F6FB5'),('practice','#C0392B')):
    m=[o['Lazega']['E1'][f'WL{l}']['nmi_'+g][0] for l in L];s=[o['Lazega']['E1'][f'WL{l}']['nmi_'+g][1] for l in L]
    ax[0].errorbar(L,m,s,fmt='-o',color=c,label='nhãn '+('văn phòng' if g=='office' else 'lĩnh vực'),capsize=3)
ax[0].set_title('Lazega');ax[0].set_xlabel('λ');ax[0].set_ylabel('NMI');ax[0].set_ylim(0.4,0.7);ax[0].legend(frameon=False,fontsize=8)
m=[o['AUCS']['E1'][f'WL{l}']['Qbar'][0] for l in L];s=[o['AUCS']['E1'][f'WL{l}']['Qbar'][1] for l in L]
ax[1].errorbar(L,m,s,fmt='-o',color='#1F6FB5',capsize=3);ax[1].set_title('AUCS');ax[1].set_xlabel('λ');ax[1].set_ylabel('Q̄');ax[1].set_ylim(0.4,0.55)
plt.tight_layout();plt.savefig(str(ROOT/'figs/e2.png'),dpi=200);plt.close()
# Hình E4: độ ổn định S của từng phương pháp (e4.png)
fig,ax=plt.subplots(1,2,figsize=(10,3.2))
for a,dn in zip(ax,('Lazega','AUCS')):
    S=o[dn]['E4'];ks=[k for k in S if k not in('WL0.5',)];a.bar(range(len(ks)),[S[k] for k in ks],color='#1F6FB5')
    a.set_xticks(range(len(ks)));a.set_xticklabels([k.replace('layer','L').replace('WL','WL ') for k in ks],rotation=45,ha='right',fontsize=8);a.set_title(dn);a.set_ylim(0,1);a.set_ylabel('Độ ổn định S')
plt.tight_layout();plt.savefig(str(ROOT/'figs/e4.png'),dpi=200);plt.close()
# In ra các số tổng hợp của E3 (chênh lệch WL-Merge so với gộp đều và C-SG-OR) để đưa vào Mục 5
for dn in ('Lazega','AUCS'):
    K=len(o[dn]['layer_names']);d0=[];d1=[];h=[]
    for k in range(K):
        for p in PS:
            r=o[dn]['E3'][f'{k}_{p}'];d0.append(r['WL0'][0]-r['WL1'][0]);d1.append(r['WL0'][0]-r['C-SG-OR'][0]);h.append(p>=0.5)
    d0,d1,h=map(np.array,(d0,d1,h))
    print(dn,'WL0-WL1 mean',d0.mean().round(3),'p>=.5',d0[h].mean().round(3),'p=1',d0[np.array([x==1.0 for x in np.tile(PS,K)])].mean().round(3),'| WL0-OR',d1.mean().round(3),'p>=.5',d1[h].mean().round(3),'wins WL0>OR',(d1>0).sum(),'/',len(d1),'WL0>WL1',(d0>0).sum())
    print('p=1 per layer',[ (o[dn]['E3'][f'{k}_1.0']['WL0'][0].__round__(2),o[dn]['E3'][f'{k}_1.0']['WL1'][0].__round__(2),o[dn]['E3'][f'{k}_1.0']['C-SG-OR'][0].__round__(2)) for k in range(K)])
