# -*- coding: utf-8 -*-
"""
Thí nghiệm E1–E5 cho đề tài "Phát hiện cộng đồng trên mạng xã hội đa lớp".

NGUỒN GỐC CỦA MÃ
- Toàn bộ tệp này được viết mới cho đề tài; KHÔNG sao chép từ mã nguồn của bài báo [2]
  (Santra et al., Front. Big Data 6:1144793, 2023).
- Thuật toán phát hiện cộng đồng đơn lớp (COMM) là hàm Louvain có sẵn trong thư viện NetworkX.
- Các thành phần dưới đây ghi rõ dựa trên nguồn nào:
    * Omega index ........ công thức của [2] (Mục 1.5.4 của báo cáo), tự cài đặt
    * C-SG-OR, C-SG-AND .. theo định nghĩa phép OR/AND giữa các lớp ở [2] (Mục 3.2 của báo cáo)
    * Modularity đa lớp .. dạng của Mucha et al. [5] (Science, 2010), tự cài đặt thuật toán Louvain tổng quát
    * WL-Merge ........... ĐỀ XUẤT CỦA ĐỀ TÀI (Mục 3.10), không có trong [2]
    * Mô hình nhiễu (E3), lấy mẫu lại cạnh (E4) .. thiết kế của đề tài (Mục 4.5)
- CE-OR của [2] CHƯA được cài đặt.

CÁCH CHẠY:  python src/run.py   (khoảng 1 phút; ghi results/results.json)

BIẾN QUY ƯỚC
- A: mảng ba chiều (số lớp K, n nút, n nút); A[k][i][j] = 1 nếu nút i, j có cạnh ở lớp k (đồ thị vô hướng, nhị phân).
- Mỗi phân hoạch là một vectơ nhãn: nhãn[i] = chỉ số cộng đồng của nút i.
- R = 20: mỗi cấu hình chạy 20 lần với hạt giống ngẫu nhiên 0..19 (Louvain có tính ngẫu nhiên).
"""
from pathlib import Path
import itertools, json, time
import networkx as nx, numpy as np, pandas as pd
from networkx.algorithms.community import louvain_communities, modularity
from sklearn.metrics import normalized_mutual_info_score as nmi, adjusted_rand_score as ari
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent.parent   # thư mục gốc của kho

# ====================================================================
# 1. ĐỌC DỮ LIỆU
# ====================================================================
def load(edges, nodes, K):
    """Đọc tệp cạnh dạng 'lớp nút nút trọng số' thành mảng A (K, n, n).
    Tiền xử lý (Mục 4.2): bỏ trọng số, bỏ khuyên, coi cạnh là vô hướng
    (Lazega có hướng: chỉ cần tồn tại một chiều thì có cạnh)."""
    idx = {v: i for i, v in enumerate(nodes)}          # đổi mã nút sang chỉ số 0..n-1
    A = np.zeros((K, len(nodes), len(nodes)), dtype=np.uint8)
    for line in open(edges):
        if not line.strip():
            continue
        a, u, v, _ = line.split()[:4]
        a, u, v = int(a) - 1, idx[int(u)], idx[int(v)]
        if u != v:                                      # bỏ khuyên
            A[a, u, v] = A[a, v, u] = 1                 # đối xứng hóa
    return A

# AUCS: 61 nút, 5 lớp; tệp nodes có 1 dòng tiêu đề
aucs_nodes = [int(l.split()[0]) for l in open(ROOT / 'data/AUCS/CS-Aarhus_nodes.txt').read().split('\n')[1:] if l.strip()]
AUCS = load(ROOT / 'data/AUCS/CS-Aarhus_multiplex.edges', aucs_nodes, 5)
# Lazega: 71 nút, 3 lớp; tệp nodes có thuộc tính của nút (dùng làm nhãn thật)
lz = pd.read_csv(ROOT / 'data/Lazega/Lazega-Law-Firm_nodes.txt', sep=r'\s+')
LAZ = load(ROOT / 'data/Lazega/Lazega-Law-Firm_multiplex.edges', list(lz.nodeID), 3)

DATA = {
    # AUCS chưa có nhãn thật -> gt rỗng (chỉ chạy các độ đo không cần nhãn)
    'AUCS': dict(A=AUCS, names=['lunch', 'facebook', 'coauthor', 'leisure', 'work'], gt={}),
    # Lazega: nhãn là thuộc tính nút do nhóm chọn (văn phòng = chính, lĩnh vực hành nghề = phụ)
    'Lazega': dict(A=LAZ, names=['advice', 'friendship', 'cowork'],
                   gt={'office': lz.nodeOffice.values, 'practice': lz.nodePractice.values}),
}

# ====================================================================
# 2. ĐỘ ĐO ĐÁNH GIÁ
# ====================================================================
def omega(c1, c2):
    """Omega index giữa hai phân hoạch: Omega = (Obs - Exp) / (1 - Exp)  (công thức của [2]).
    Obs = tỉ lệ cặp nút mà hai phân hoạch 'đồng ý' (cùng cộng đồng hoặc cùng khác cộng đồng);
    Exp = giá trị kỳ vọng nếu ngẫu nhiên. Với phân hoạch rời nhau, kết quả trùng với ARI."""
    c1 = np.asarray(c1); c2 = np.asarray(c2); n = len(c1)
    s1 = (c1[:, None] == c1[None, :]); s2 = (c2[:, None] == c2[None, :])   # cặp nút cùng cộng đồng?
    iu = np.triu_indices(n, 1)                                              # chỉ xét mỗi cặp một lần
    s1 = s1[iu]; s2 = s2[iu]; N = len(s1)                                   # N = số cặp nút
    obs = np.mean(s1 == s2)
    exp = ((s1.sum() * s2.sum()) + ((N - s1.sum()) * (N - s2.sum()))) / N ** 2
    return (obs - exp) / (1 - exp)

def lab(parts, n):
    """Đổi danh sách các cộng đồng (tập nút) thành vectơ nhãn độ dài n."""
    l = np.zeros(n, int)
    for i, p in enumerate(parts):
        for v in p:
            l[v] = i
    return l

def groups(c):
    """Đổi vectơ nhãn thành danh sách các nhóm nút (định dạng NetworkX cần cho modularity)."""
    parts = {}
    for v, x in enumerate(c):
        parts.setdefault(x, []).append(v)
    return list(parts.values())

def comm(W, seed):
    """COMM: thuật toán phát hiện cộng đồng đơn lớp dùng chung cho mọi phương pháp (Louvain, có trọng số).
    W là ma trận kề (có thể có trọng số)."""
    return lab(louvain_communities(nx.from_numpy_array(W), weight='weight', seed=int(seed)), len(W))

def Qmean(A, c):
    """Q̄ = modularity trung bình của phân hoạch c trên từng lớp gốc (Mục 4.4).
    Độ đo KHÔNG cần nhãn; bỏ qua lớp không có cạnh."""
    q = []
    for k in range(len(A)):
        G = nx.from_numpy_array(A[k].astype(float))
        if G.number_of_edges() == 0:
            continue
        q.append(modularity(G, groups(c)))
    return float(np.mean(q))

# ====================================================================
# 3. CÁC PHƯƠNG PHÁP
# ====================================================================
def layer_stats(A, seed):
    """Với mỗi lớp: chạy COMM riêng, rồi tính
       q_l = modularity của phân hoạch lớp đó trên chính lớp đó,
       a_l = NMI trung bình giữa phân hoạch lớp l và các lớp còn lại (độ 'đồng thuận').
    Đây là bước đầu của WL-Merge (đề xuất của đề tài)."""
    K = len(A)
    L = [comm(A[k].astype(float), seed) for k in range(K)]
    q = [modularity(nx.from_numpy_array(A[k].astype(float)), groups(L[k])) if A[k].sum() else 0 for k in range(K)]
    q = np.array(q)
    a = np.array([np.mean([nmi(L[k], L[m]) for m in range(K) if m != k]) for k in range(K)])
    return L, q, a

def wlmerge(A, lam, seed, stats=None):
    """WL-Merge (ĐỀ XUẤT CỦA ĐỀ TÀI, Mục 3.10): gộp các lớp thành một mạng có trọng số rồi chạy COMM.
       u_l = q_l * a_l                      (độ hữu ích của lớp)
       w_l = lam/K + (1-lam) * u_l / sum(u)  (lam = 1: gộp đều; lam = 0: hoàn toàn theo độ hữu ích)
       A_w = sum_l w_l * A_l
    Trả về (phân hoạch, vectơ trọng số w)."""
    K = len(A)
    L, q, a = stats if stats else layer_stats(A, seed)
    u = q * a
    w = lam / K + (1 - lam) * u / u.sum()
    W = np.tensordot(w, A.astype(float), axes=1)      # mạng gộp có trọng số
    return comm(W, seed), w

def csg_or(A, seed):
    """C-SG-OR (phép OR của [2]): hợp các cạnh của mọi lớp thành một đồ thị nhị phân rồi chạy COMM."""
    return comm((A.sum(0) > 0).astype(float), seed)

def csg_and(A, seed):
    """C-SG-AND (phép AND của [2]): chỉ giữ cạnh có mặt ở MỌI lớp rồi chạy COMM."""
    return comm((A.min(0) > 0).astype(float), seed)

def glouvain(B, seed):
    """Louvain tổng quát cho ma trận modularity B (có thể có phần tử âm): cực đại hóa tổng B[i][j]
    trên các cặp nút cùng cộng đồng. NetworkX không có sẵn nên tự cài đặt.
    Pha 1: chuyển từng nút sang cộng đồng làm tăng điều kiện nhất; lặp đến khi không cải thiện.
    Pha 2: gộp mỗi cộng đồng thành một nút mới (P^T B P) rồi lặp lại."""
    rng = np.random.default_rng(seed)
    N = len(B); memb = np.arange(N); Bc = B.copy()
    while True:
        m = len(Bc); g = np.arange(m); improved = False; moved = True
        while moved:                                    # pha 1
            moved = False
            for i in rng.permutation(m):
                a = g[i]
                sums = np.bincount(g, weights=Bc[i], minlength=m)   # tổng B từ i tới từng cộng đồng
                gain = sums - (sums[a] - Bc[i, i])                  # lợi ích khi chuyển i sang cộng đồng đó
                gain[a] = 0
                b = int(np.argmax(gain))
                if gain[b] > 1e-12:
                    g[i] = b; moved = True; improved = True
        if not improved:
            break
        u = np.unique(g); idx = {c: t for t, c in enumerate(u)}; g2 = np.array([idx[c] for c in g])
        P = np.zeros((m, len(u))); P[np.arange(m), g2] = 1
        Bc = P.T @ Bc @ P; memb = g2[memb]               # pha 2: gộp cộng đồng
        if len(u) == m:
            break
    return memb

def multimod(A, seed, omg=1.0, gam=1.0):
    """Modularity đa lớp (dạng Mucha et al. [5]) với hệ số ghép lớp omg = 1, gam = 1.
    Dựng 'siêu đồ thị' K*n nút (mỗi nút xuất hiện ở mọi lớp):
      - trong mỗi lớp: B = A - gam * (k_i k_j)/(2m)   (so với mô hình ngẫu nhiên của chính lớp đó)
      - giữa các bản sao của cùng một nút ở hai lớp: cộng omg
    Chạy glouvain, rồi lấy phân hoạch chung: hai nút cùng cộng đồng nếu chúng cùng cộng đồng ở
    một phần lớn các lớp (ma trận đồng thuộc), rồi chạy COMM trên ma trận đó.
    Lưu ý: omg = 1 và cách lấy phân hoạch chung là lựa chọn của đề tài."""
    K, n, _ = A.shape; N = K * n; B = np.zeros((N, N))
    for k in range(K):
        Ak = A[k].astype(float); d = Ak.sum(1); m2 = d.sum()
        if m2 > 0:
            B[k * n:(k + 1) * n, k * n:(k + 1) * n] = Ak - gam * np.outer(d, d) / m2
    for i in range(n):
        for k, m in itertools.combinations(range(K), 2):
            B[k * n + i, m * n + i] += omg; B[m * n + i, k * n + i] += omg
    sc = glouvain(B, seed).reshape(K, n)                 # sc[k][i] = cộng đồng của nút i ở lớp k
    M = np.mean([(sc[k][:, None] == sc[k][None, :]) for k in range(K)], axis=0).astype(float)
    np.fill_diagonal(M, 0)
    return comm(M, seed)

def run_all(A, seed, lams=(0, 0.2, 0.5, 1)):
    """Chạy mọi phương pháp một lần với một hạt giống. Trả về (dict phân hoạch, thống kê lớp).
    Khóa: layer1..K (từng lớp), C-SG-OR, C-SG-AND, MultiMod, WL<lam> (WL1 = gộp đều)."""
    st = layer_stats(A, seed); res = {}
    for k in range(len(A)):
        res[f'layer{k+1}'] = st[0][k]
    res['C-SG-OR'] = csg_or(A, seed); res['C-SG-AND'] = csg_and(A, seed); res['MultiMod'] = multimod(A, seed)
    for lam in lams:
        res[f'WL{lam}'] = wlmerge(A, lam, seed, st)[0]
    return res, st

R = 20
out = {}

# ====================================================================
# 4. E1 (độ chính xác), E2 (ảnh hưởng của lambda), E5 (trọng số các lớp)
# ====================================================================
for dn, d in DATA.items():
    A = d['A']
    out[dn] = {'stats': {'n': int(A.shape[1]),
                         'edges': [int(np.triu(A[k]).sum()) for k in range(len(A))],          # số cạnh mỗi lớp
                         'connected': [int((A[k].sum(1) > 0).sum()) for k in range(len(A))]}}  # số nút có cạnh mỗi lớp
    runs = [run_all(A, s) for s in range(R)]            # 20 lần chạy, hạt giống 0..19
    E1 = {}
    for m in runs[0][0]:
        row = {'Qbar': [Qmean(A, r[0][m]) for r in runs],             # độ đo không cần nhãn
               'ncomm': [len(set(r[0][m])) for r in runs]}            # số cộng đồng tìm được
        for g, y in d['gt'].items():                                   # độ đo so với nhãn thật (chỉ Lazega)
            row['nmi_' + g] = [nmi(y, r[0][m]) for r in runs]
            row['ari_' + g] = [ari(y, r[0][m]) for r in runs]
            row['omega_' + g] = [omega(y, r[0][m]) for r in runs]
        E1[m] = {k: (float(np.mean(v)), float(np.std(v))) for k, v in row.items()}   # (trung bình, độ lệch chuẩn)
        E1[m]['_raw'] = row                                                           # giữ giá trị từng lần chạy
    out[dn]['E1'] = E1
    qs = np.array([r[1][1] for r in runs]); as_ = np.array([r[1][2] for r in runs])
    out[dn]['E5'] = {'q': qs.mean(0).tolist(), 'a': as_.mean(0).tolist(), 'u': (qs * as_).mean(0).tolist(),
                     'w': {str(l): np.mean([wlmerge(A, l, s, runs[s][1])[1] for s in range(R)], axis=0).tolist()
                           for l in (0, 0.2, 0.5, 1)}}     # trọng số w_l trung bình theo từng lambda
    out[dn]['layer_names'] = d['names']

# ====================================================================
# 5. E3: CHỊU NHIỄU THEO LỚP (mô hình nhiễu do đề tài thiết kế)
# ====================================================================
def corrupt(A, k, p, rng):
    """Phá hỏng lớp k: xóa ngẫu nhiên tỉ lệ p số cạnh rồi thêm lại đúng ngần ấy cạnh ngẫu nhiên
    (giữ nguyên số cạnh). p = 0: giữ nguyên; p = 1: lớp hoàn toàn ngẫu nhiên."""
    B = A.copy(); n = A.shape[1]
    iu = np.array(np.nonzero(np.triu(A[k]))).T; m = len(iu)      # danh sách cạnh hiện có
    nr = int(round(p * m))
    if nr == 0:
        return B
    for t in rng.choice(m, nr, replace=False):                   # xóa nr cạnh
        i, j = iu[t]; B[k, i, j] = B[k, j, i] = 0
    cnt = 0
    while cnt < nr:                                              # thêm nr cạnh ngẫu nhiên chưa có
        i, j = rng.integers(0, n, 2)
        if i != j and B[k, i, j] == 0:
            B[k, i, j] = B[k, j, i] = 1; cnt += 1
    return B

PS = [0, 0.1, 0.3, 0.5, 0.7, 1.0]                                # các mức nhiễu p
for dn, d in DATA.items():
    A = d['A']; K = len(A); E3 = {}
    ref = [run_all(A, r)[0] for r in range(R)]                                       # kết quả trên dữ liệu sạch (làm mốc cho AUCS)
    for k in range(K):                                           # lần lượt phá hỏng từng lớp
        for p in PS:
            acc = {'WL0': [], 'WL1': [], 'C-SG-OR': [], 'w_noisy': []}
            for r in range(R):
                rng = np.random.default_rng(1000 * k + r); B = corrupt(A, k, p, rng)
                st = layer_stats(B, r)
                c0, w = wlmerge(B, 0, r, st); c1, _ = wlmerge(B, 1, r, st); co = csg_or(B, r)
                for key, c in (('WL0', c0), ('WL1', c1), ('C-SG-OR', co)):
                    # Điểm: Lazega -> NMI với nhãn văn phòng; AUCS (không nhãn) -> NMI với phân hoạch
                    # của CHÍNH phương pháp đó trên dữ liệu sạch (chỉ đo mức tự nhất quán, không đo độ đúng).
                    acc[key].append(nmi(d['gt']['office'], c) if d['gt'] else nmi(ref[r][key], c))
                acc['w_noisy'].append(w[k])                      # trọng số WL-Merge (lam = 0) của lớp bị nhiễu
            E3[f'{k}_{p}'] = {a: (float(np.mean(v)), float(np.std(v))) for a, v in acc.items()}
    out[dn]['E3'] = E3

# ====================================================================
# 6. E4: ĐỘ ỔN ĐỊNH khi lấy mẫu lại 90% cạnh mỗi lớp
# ====================================================================
def resample(A, rng, frac=0.9):
    """Giữ ngẫu nhiên tỉ lệ frac số cạnh của mỗi lớp (bỏ phần còn lại)."""
    B = A.copy()
    for k in range(len(A)):
        iu = np.array(np.nonzero(np.triu(A[k]))).T
        for t in rng.choice(len(iu), len(iu) - int(round(frac * len(iu))), replace=False):
            i, j = iu[t]; B[k, i, j] = B[k, j, i] = 0
    return B

for dn, d in DATA.items():
    A = d['A']; rng = np.random.default_rng(7)
    runs = [run_all(resample(A, rng), s)[0] for s in range(R)]   # 20 bản lấy mẫu lại
    # Độ ổn định S = NMI trung bình giữa mọi cặp trong 20 kết quả (Mục 4.4); S gần 1 là ổn định
    out[dn]['E4'] = {m: float(np.mean([nmi(runs[i][m], runs[j][m]) for i, j in itertools.combinations(range(R), 2)]))
                     for m in runs[0]}

# ====================================================================
# 7. THỜI GIAN CHẠY (giây mỗi lần, trung bình 10 lần; phụ thuộc máy)
# ====================================================================
for dn, d in DATA.items():
    A = d['A']; T = {}
    for name, f in (('C-SG-OR', lambda s: csg_or(A, s)), ('MultiMod', lambda s: multimod(A, s)),
                    ('WL-Merge', lambda s: wlmerge(A, 0.2, s))):
        t = time.time(); [f(s) for s in range(10)]; T[name] = (time.time() - t) / 10
    out[dn]['time'] = T

# ====================================================================
# 8. KIỂM ĐỊNH WILCOXON (ghép cặp trên 20 lần chạy; chỉ Lazega)
# ====================================================================
def pv(a, b, key):
    """p-value của kiểm định Wilcoxon giữa hai phương pháp a, b theo độ đo key.
    Lưu ý: 20 lần chạy chỉ phản ánh tính ngẫu nhiên của Louvain trên cùng một dữ liệu."""
    x = np.array(out['Lazega']['E1'][a]['_raw'][key]); y = np.array(out['Lazega']['E1'][b]['_raw'][key])
    try:
        return float(wilcoxon(x, y).pvalue)
    except Exception:
        return None

out['Lazega']['wilcoxon'] = {f'{a}_vs_{b}_{g}': pv(a, b, 'nmi_' + g) for g in ('office', 'practice')
                             for a, b in (('WL0.2', 'WL1'), ('WL0.2', 'C-SG-OR'), ('WL0', 'WL1'))}

json.dump(out, open(ROOT / 'results/results.json', 'w'), indent=1, default=float)
print('done')
