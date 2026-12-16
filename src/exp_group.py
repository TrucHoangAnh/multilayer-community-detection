"""exp_group.py - thi nghiem so sanh cac cach gop lop / tach lop.

Dinh dang du lieu:
  --layers  moi lop mot file canh: moi dong "u v [trong so]" (cach nhau bang dau cach, phay hoac tab)
  --labels  file nhan that (chi dung de DANH GIA): moi dong "dinh nhan"

Che do:
  group  csg_or, csg_and, multimod, wlmerge (luoi lambda)        -> results_group.json
  ce     CE-AND, CE-OR (w_a, w_f), CE-OR-B (+ multinet neu co)   -> results_C.json
  noise  E8: thay mot lop bang canh ngau nhien (p = 0.3, 0.7, 1) -> results_noise.json
  time   E9: thoi gian theo so dinh n (mang tong hop)            -> results_time.json
  split  chon lambda theo Q-bar tren hat giong 0-9, bao cao tren 10-19
  cov    WL-Merge co them do phu c_l: trong so lop va do chinh xac
  bridge E7: mang tong hop 2 lop, tang dan canh cau; beta* chon tren hat giong 100-102
  all    chay tat ca cho AUCS va Lazega (thu muc --data) -> results_group.json, results_C.json

Moi phuong phap chay 20 lan, hat giong 0..19; bao cao trung binh +- do lech chuan.
Vi du:
  python exp_group.py group --layers l1.txt l2.txt l3.txt --labels truth.txt --out results_group.json
"""
import argparse, json, os, time, random, itertools
import numpy as np
import networkx as nx
from decoupling import (comm, to_labels, union_graph, intersection_graph,
                        layer_partitions, ce_and, ce_or, ce_or_b)

SEEDS = range(20)
LAMBDAS = (0.0, 0.25, 0.5, 0.75, 1.0)


# ------------------------------------------------------------------ du lieu
def load(path):
    """Doc file canh: bo trong so, bo khuyen, coi canh vo huong."""
    G = nx.Graph()
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line[0] in "#%":
                continue
            t = line.replace(",", " ").split()
            if len(t) < 2 or t[0] == t[1]:
                continue
            G.add_edge(t[0], t[1])
    return G


def load_layers(paths):
    layers = [load(p) for p in paths]
    nodes = sorted(set().union(*[set(g.nodes()) for g in layers]))
    for g in layers:
        g.add_nodes_from(nodes)
    return layers


def load_labels(path):
    lab = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            t = line.replace(",", " ").split()
            if len(t) >= 2:
                lab[t[0]] = t[1]
    return lab


# ----------------------------------------------------------------- do luong
def _contingency(a, b, nodes):
    ia = {x: i for i, x in enumerate(sorted(set(a[v] for v in nodes), key=str))}
    ib = {x: i for i, x in enumerate(sorted(set(b[v] for v in nodes), key=str))}
    T = np.zeros((len(ia), len(ib)))
    for v in nodes:
        T[ia[a[v]], ib[b[v]]] += 1
    return T


def nmi(a, b, nodes):
    T = _contingency(a, b, nodes)
    n = T.sum()
    pa, pb = T.sum(1) / n, T.sum(0) / n
    nz = T > 0
    P = T / n
    mi = (P[nz] * np.log(P[nz] / np.outer(pa, pb)[nz])).sum()
    ha = -(pa[pa > 0] * np.log(pa[pa > 0])).sum()
    hb = -(pb[pb > 0] * np.log(pb[pb > 0])).sum()
    if ha == 0 and hb == 0:
        return 1.0
    return float(mi / ((ha + hb) / 2)) if (ha + hb) > 0 else 0.0


def ari(a, b, nodes):
    T = _contingency(a, b, nodes)
    c2 = lambda x: x * (x - 1) / 2
    s = c2(T).sum()
    sa, sb = c2(T.sum(1)).sum(), c2(T.sum(0)).sum()
    tot = c2(T.sum())
    exp = sa * sb / tot if tot else 0
    mx = (sa + sb) / 2
    return float((s - exp) / (mx - exp)) if mx != exp else 1.0


def omega(c1, c2, nodes):
    """Chi so omega (Collins-Dent) cho cong dong co the chong lan.
    c1, c2: list cac tap dinh, hoac dict dinh -> nhan (khong chong lan).
    Voi phan hoach khong chong lan, omega = ARI (sai khac ~1e-16)."""
    def as_cover(c):
        if isinstance(c, dict):
            d = {}
            for v, k in c.items():
                d.setdefault(k, set()).add(v)
            return list(d.values())
        return c
    idx = {v: i for i, v in enumerate(nodes)}
    n = len(nodes)
    iu = np.triu_indices(n, 1)

    def shared(cover):
        M = np.zeros((n, len(cover)), dtype=np.int32)
        for k, c in enumerate(cover):
            for v in c:
                M[idx[v], k] = 1
        return (M @ M.T)[iu]
    s1, s2 = shared(as_cover(c1)), shared(as_cover(c2))
    N = len(s1)
    obs = np.mean(s1 == s2)
    mx = int(max(s1.max(), s2.max()))
    exp = sum(np.sum(s1 == j) * np.sum(s2 == j) for j in range(mx + 1)) / N ** 2
    return float((obs - exp) / (1 - exp)) if exp < 1 else 1.0


def to_cover(part):
    d = {}
    for v, k in part.items():
        d.setdefault(k, set()).add(v)
    return list(d.values())


def mean_layer_modularity(part, layers):
    cov = to_cover(part)
    qs = [nx.community.modularity(g, cov) for g in layers if g.number_of_edges()]
    return float(np.mean(qs)) if qs else 0.0


# ------------------------------------------------------------ 4 phuong phap chinh
def csg_or(layers, seed=0):
    """C-SG-OR: Louvain tren mang OR (hop cac lop)."""
    return to_labels(comm(union_graph(layers), seed))


def csg_and(layers, seed=0):
    """C-SG-AND: Louvain tren mang AND (giao cac lop)."""
    return to_labels(comm(intersection_graph(layers), seed))


def multimod(layers, seed=0, omega_c=1.0, gamma=1.0):
    """Modularity da lop (Mucha va cs.), ghep lop dang multiplex voi he so noi lop omega_c.
    Louvain tu cai dat tren mang sieu (dinh,lop); moi dinh lay nhan chiem da so qua cac lop."""
    nodes = list(layers[0].nodes())
    L, n = len(layers), len(nodes)
    idx = {v: i for i, v in enumerate(nodes)}
    N = n * L
    adj = [dict() for _ in range(N)]
    K = np.zeros((N, L))
    m2 = np.zeros(L)
    for l, g in enumerate(layers):
        for u, v in g.edges():
            i, j = l * n + idx[u], l * n + idx[v]
            adj[i][j] = adj[i].get(j, 0) + 1
            adj[j][i] = adj[j].get(i, 0) + 1
            K[i, l] += 1
            K[j, l] += 1
            m2[l] += 2
    for v in range(n):
        for l1, l2 in itertools.permutations(range(L), 2):
            adj[l1 * n + v][l2 * n + v] = omega_c
    m2 = np.maximum(m2, 1)
    rng = random.Random(seed)
    final = list(range(N))
    cur_adj, cur_K = adj, K
    while True:
        m = len(cur_adj)
        c = list(range(m))
        S = cur_K.copy()
        moved = True
        while moved:
            moved = False
            order = list(range(m))
            rng.shuffle(order)
            for i in order:
                ci = c[i]
                S[ci] -= cur_K[i]
                w = {}
                for j, wt in cur_adj[i].items():
                    w[c[j]] = w.get(c[j], 0) + wt
                w.setdefault(ci, 0)
                best, bs = ci, w[ci] - gamma * np.sum(cur_K[i] * S[ci] / m2)
                for cc, wc in w.items():
                    sc = wc - gamma * np.sum(cur_K[i] * S[cc] / m2)
                    if sc > bs + 1e-12:
                        best, bs = cc, sc
                S[best] += cur_K[i]
                if best != ci:
                    c[i] = best
                    moved = True
        labs = {x: k for k, x in enumerate(sorted(set(c)))}
        c = [labs[x] for x in c]
        k = len(labs)
        final = [c[f] for f in final]
        if k == m:
            break
        new_adj = [dict() for _ in range(k)]
        new_K = np.zeros((k, L))
        for i in range(m):
            new_K[c[i]] += cur_K[i]
            for j, wt in cur_adj[i].items():
                if c[i] != c[j]:
                    new_adj[c[i]][c[j]] = new_adj[c[i]].get(c[j], 0) + wt
        cur_adj, cur_K = new_adj, new_K
    part = {}
    for v in nodes:
        votes = [final[l * n + idx[v]] for l in range(L)]
        part[v] = max(sorted(set(votes)), key=votes.count)
    return part


def wlmerge(layers, seed=0, lam=0.5, use_cov=False):
    """WL-Merge: gop lop co trong so (phuong phap doi chung cua nhom).
       u_l = q_l * a_l (* c_l neu use_cov)     w_l = lam/K + (1-lam) * u_l / sum(u)
    q_l : modularity cua phan hoach rieng lop l tren lop l
    a_l : do dong thuan = NMI trung binh giua phan hoach lop l va cac lop con lai
    c_l : do phu = ti le dinh co it nhat mot canh o lop l
    GIA DINH: dinh nghia a_l o day la NMI trung binh; neu bao cao dung dinh nghia khac
    thi sua ham agreement ben duoi."""
    nodes = list(layers[0].nodes())
    K = len(layers)
    parts = layer_partitions(layers, seed)
    q = [nx.community.modularity(g, to_cover(p)) if g.number_of_edges() else 0.0
         for g, p in zip(layers, parts)]
    a = [1.0 if K == 1 else
         float(np.mean([nmi(parts[l], parts[m], nodes) for m in range(K) if m != l]))
         for l in range(K)]
    cvg = [sum(1 for v in nodes if g.degree(v) > 0) / len(nodes) for g in layers]
    u = [max(q[l], 0) * a[l] * (cvg[l] if use_cov else 1) for l in range(K)]
    s = sum(u)
    w = [lam / K + (1 - lam) * (u[l] / s if s > 0 else 1 / K) for l in range(K)]
    G = nx.Graph()
    G.add_nodes_from(nodes)
    for wl, g in zip(w, layers):
        for x, y in g.edges():
            G.add_edge(x, y, weight=G[x][y]["weight"] + wl if G.has_edge(x, y) else wl)
    return to_labels(comm(G, seed, weight="weight"))


# --------------------------------------------------- baseline multinet (tuy chon)
def multinet_methods(layer_paths):
    """Baseline thu vien multinet [7] qua goi `uunet`. Ten ham theo goi multinet;
    KIEM TRA lai ten ham/cot ket qua voi phien ban uunet da cai (chua chay thu o day)."""
    try:
        import uunet.multinet as ml
    except Exception:
        return {}
    net = ml.empty()
    for l, p in enumerate(layer_paths):
        G = load(p)
        ml.add_nx_layer(net, G, f"L{l}")
    out = {}
    for nm in ("abacus", "infomap", "glouvain", "flat_ec", "flat_nw", "mdlp", "clique_percolation"):
        fn = getattr(ml, nm, None)
        if fn is None:
            continue
        if nm in ("abacus", "clique_percolation"):
            fn = (lambda n, f=fn: f(n, 3, 1))       # tham so mac dinh: k = 3, m = 1

        def run(layers, seed=0, fn=fn):
            res = fn(net)                           # bang: actor, layer, cid
            votes = {}
            for a, c in zip(res["actor"], res["cid"]):
                votes.setdefault(str(a), {}).setdefault(c, 0)
                votes[str(a)][c] += 1               # nhan chiem da so qua cac lop
            nodes = list(layers[0].nodes())
            return {v: (max(votes[v], key=votes[v].get) if v in votes else f"s{v}") for v in nodes}
        out[nm] = run
    return out


# ------------------------------------------------------------ chay thi nghiem
def evaluate(part, layers, truth):
    nodes = list(layers[0].nodes())
    r = {"ncomm": len(set(part.values())), "Qbar": mean_layer_modularity(part, layers)}
    if truth:
        t = {v: truth.get(v, f"?{v}") for v in nodes}
        r["NMI"] = nmi(part, t, nodes)
        r["ARI"] = ari(part, t, nodes)
        r["omega"] = omega(part, t, nodes)
    return r


def run_method(fn, layers, truth, seeds=SEEDS):
    rows, parts, times, extra = [], [], [], []
    for s in seeds:
        t0 = time.perf_counter()
        out = fn(layers, seed=s)
        times.append(time.perf_counter() - t0)
        part, info = out if isinstance(out, tuple) else (out, {})
        parts.append(part)
        rows.append(evaluate(part, layers, truth))
        extra.append(info)
    nodes = list(layers[0].nodes())
    res = {}
    for k in rows[0]:
        v = np.array([r[k] for r in rows], dtype=float)
        res[k] = {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0}
    st = [nmi(a, b, nodes) for a, b in itertools.combinations(parts, 2)]
    res["S"] = float(np.mean(st)) if st else 1.0           # do on dinh giua cac lan chay
    res["time"] = {"mean": float(np.mean(times)), "std": float(np.std(times))}
    if extra and "beta" in extra[0]:
        res["beta"] = {"mean": float(np.mean([e["beta"] for e in extra])),
                       "values": [e["beta"] for e in extra]}
    return res


def show(name, r):
    f = lambda k: f"{r[k]['mean']:.3f}±{r[k]['std']:.3f}" if k in r else "  -  "
    print(f"{name:22s} NMI {f('NMI')}  ARI {f('ARI')}  omega {f('omega')}  "
          f"Qbar {f('Qbar')}  #C {r['ncomm']['mean']:.1f}  S {r['S']:.3f}  "
          f"t {r['time']['mean']:.3f}s")


def agreement(fn_a, fn_b, layers, seeds=SEEDS):
    """NMI trung binh giua hai phuong phap (cung hat giong), vd CE-OR-B voi C-SG-OR."""
    nodes = list(layers[0].nodes())
    v = []
    for s in seeds:
        a, b = fn_a(layers, seed=s), fn_b(layers, seed=s)
        a = a[0] if isinstance(a, tuple) else a
        b = b[0] if isinstance(b, tuple) else b
        v.append(nmi(a, b, nodes))
    return float(np.mean(v))


# ------------------------------------------------------------ mang tong hop (E8, E9)
def planted(n, L, k, d_in=10, d_out=2, seed=0):
    """Mang da lop co cau truc: k cong dong, moi lop sinh doc lap.
    d_in / d_out: bac ky vong trong / ngoai cong dong cua moi dinh."""
    rnd = random.Random(seed)
    nodes = [str(i) for i in range(n)]
    truth = {str(i): str(i % k) for i in range(n)}
    blocks = [[str(i) for i in range(c, n, k)] for c in range(k)]
    layers = []
    for l in range(L):
        g = nx.Graph()
        g.add_nodes_from(nodes)
        for b in blocks:
            p = min(1.0, d_in / max(len(b) - 1, 1))
            h = nx.fast_gnp_random_graph(len(b), p, seed=rnd.randrange(10**9))
            g.add_edges_from((b[i], b[j]) for i, j in h.edges())
        m_out = int(n * d_out / 2)
        while m_out > 0:
            u, v = rnd.sample(nodes, 2)
            if truth[u] != truth[v]:
                g.add_edge(u, v)
                m_out -= 1
        layers.append(g)
    return layers, truth


def corrupt(layers, idx, p, seed=0):
    """Thay ti le p so canh cua lop idx bang canh ngau nhien (giu nguyen so canh)."""
    rnd = random.Random(seed)
    g = layers[idx]
    nodes = list(g.nodes())
    edges = list(g.edges())
    k = int(round(p * len(edges)))
    drop = set(rnd.sample(range(len(edges)), k))
    h = nx.Graph()
    h.add_nodes_from(nodes)
    h.add_edges_from(e for i, e in enumerate(edges) if i not in drop)
    while h.number_of_edges() < len(edges):
        u, v = rnd.sample(nodes, 2)
        h.add_edge(u, v)
    out = list(layers)
    out[idx] = h
    return out


# ------------------------------------------------------- chia du lieu (chon lambda)
def lambda_split(layers, truth, sel_seeds=range(10), rep_seeds=range(10, 20)):
    """Chon lambda cua WL-Merge theo Q-bar (KHONG dung nhan) tren hat giong 0-9,
    roi bao cao ket qua cua lambda da chon tren hat giong 10-19."""
    sel = {}
    for lam in LAMBDAS:
        r = run_method(lambda L, seed=0, lam=lam: wlmerge(L, seed, lam), layers, None, sel_seeds)
        sel[lam] = r["Qbar"]["mean"]
    best = max(sel, key=sel.get)
    rep = run_method(lambda L, seed=0: wlmerge(L, seed, best), layers, truth, rep_seeds)
    return {"selection_Qbar": {str(k): v for k, v in sel.items()}, "best_lambda": best,
            "report": rep}


def wl_weights(layers, seed=0, lam=0.0, use_cov=False):
    """Trong so w_l cua WL-Merge o mot hat giong (de xem lop thua co bi uu ai khong)."""
    nodes = list(layers[0].nodes())
    K = len(layers)
    parts = layer_partitions(layers, seed)
    q = [nx.community.modularity(g, to_cover(p)) if g.number_of_edges() else 0.0
         for g, p in zip(layers, parts)]
    a = [float(np.mean([nmi(parts[l], parts[m], nodes) for m in range(K) if m != l]))
         for l in range(K)]
    c = [sum(1 for v in nodes if g.degree(v) > 0) / len(nodes) for g in layers]
    u = [max(q[l], 0) * a[l] * (c[l] if use_cov else 1) for l in range(K)]
    s = sum(u)
    return [lam / K + (1 - lam) * x / s for x in u], c


# ------------------------------------------------------------ E7: canh cau
def sbm_layers(n=1000, k=10, L=2, p_in=0.1, p_out=0.01, seed=0):
    """Mang multiplex tong hop: k cong dong deu nhau; moi lop la mot SBM sinh doc lap
    voi xac suat canh trong cong dong p_in va ngoai cong dong p_out."""
    rng = np.random.default_rng(seed)
    nodes = [str(i) for i in range(n)]
    blk = np.arange(n) % k
    truth = {nodes[i]: str(blk[i]) for i in range(n)}
    layers = []
    n_out = n * (n - 1) // 2 - k * (n // k) * (n // k - 1) // 2
    for _ in range(L):
        g = nx.Graph()
        g.add_nodes_from(nodes)
        for b in range(k):
            members = [nodes[i] for i in range(n) if blk[i] == b]
            h = nx.fast_gnp_random_graph(len(members), p_in, seed=int(rng.integers(10**9)))
            g.add_edges_from((members[i], members[j]) for i, j in h.edges())
        m = int(rng.binomial(n_out, p_out))
        added = 0
        while added < m:
            u, v = rng.integers(0, n, 2)
            if blk[u] != blk[v] and not g.has_edge(nodes[u], nodes[v]):
                g.add_edge(nodes[u], nodes[v])
                added += 1
        layers.append(g)
    return layers, truth


def bridge_fraction(layers, parts):
    """Ti le canh cau tren mang OR: canh co hai dau o cong dong khac nhau o MOI lop."""
    G = union_graph(layers)
    if G.number_of_edges() == 0:
        return 0.0
    return sum(all(p[u] != p[v] for p in parts) for u, v in G.edges()) / G.number_of_edges()


def bridge_experiment(p_outs=(0.002, 0.005, 0.01, 0.015, 0.02), seeds=SEEDS,
                      val_seeds=(100, 101, 102), n=1000, k=10, L=2, p_in=0.1):
    from decoupling import BETAS
    try:
        from scipy.stats import wilcoxon
    except Exception:
        wilcoxon = None
    out = {}
    for po in p_outs:
        # beta* chon tren mang kiem dinh (seed 100-102) theo modularity tren mang OR, khong dung nhan
        qs = {b: [] for b in BETAS}
        for vs in val_seeds:
            lay, _ = sbm_layers(n, k, L, p_in, po, seed=vs)
            parts = layer_partitions(lay, 0)
            for b in BETAS:
                part, _ = ce_or_b(lay, 0, betas=(b,), parts=parts)
                qs[b].append(nx.community.modularity(union_graph(lay), to_cover(part)))
        beta_star = max(BETAS, key=lambda b: np.mean(qs[b]))
        rows = {m: {"NMI": [], "agree": []} for m in ("C-SG-OR", "CE-OR", "CE-OR-B(beta*)", "CE-OR-B(auto)")}
        frac, betas = [], []
        for s in seeds:
            lay, truth = sbm_layers(n, k, L, p_in, po, seed=s)
            nodes = list(lay[0].nodes())
            parts = layer_partitions(lay, s)
            frac.append(bridge_fraction(lay, parts))
            ref = csg_or(lay, s)
            res = {"C-SG-OR": ref,
                   "CE-OR": ce_or(lay, s, parts=parts)[0],
                   "CE-OR-B(beta*)": ce_or_b(lay, s, betas=(beta_star,), parts=parts)[0]}
            auto, info = ce_or_b(lay, s, parts=parts)
            res["CE-OR-B(auto)"] = auto
            betas.append(info["beta"])
            for m, part in res.items():
                rows[m]["NMI"].append(nmi(part, truth, nodes))
                rows[m]["agree"].append(nmi(part, ref, nodes))
        r = {"bridge_fraction": float(np.mean(frac)), "beta_star": beta_star,
             "beta_auto_mean": float(np.mean(betas)), "methods": {}}
        for m, v in rows.items():
            r["methods"][m] = {k_: {"mean": float(np.mean(x)), "std": float(np.std(x, ddof=1))}
                               for k_, x in v.items()}
        if wilcoxon is not None:
            a, b = rows["CE-OR-B(auto)"]["NMI"], rows["CE-OR"]["NMI"]
            try:
                pv = float(wilcoxon(a, b).pvalue)
                r["wilcoxon_p_CEORB_vs_CEOR"] = None if pv != pv else pv   # NaN (moi cap bang nhau) -> null de JSON hop le
            except ValueError:            # hai day trung nhau hoan toan
                r["wilcoxon_p_CEORB_vs_CEOR"] = 1.0
        out[str(po)] = r
        print(f"p_out={po}: canh cau {r['bridge_fraction']*100:.1f}%  beta*={beta_star}  " +
              "  ".join(f"{m} NMI {v['NMI']['mean']:.3f}" for m, v in r["methods"].items()))
    return out


# --------------------------------------------------------- chay tat ca (AUCS, Lazega)
def run_all(data_dir, out_group="results_group.json", out_c="results_C.json"):
    import glob, os
    sets = {
        "AUCS": (sorted(glob.glob(os.path.join(data_dir, "AUCS", "AUCS_layer*.txt"))), {}),
        "Lazega": (sorted(glob.glob(os.path.join(data_dir, "Lazega", "Lazega_layer*.txt"))),
                   {"office": os.path.join(data_dir, "Lazega", "Lazega_labels_office.txt"),
                    "practice": os.path.join(data_dir, "Lazega", "Lazega_labels_practice.txt")}),
    }
    G, C = {}, {}
    ce_methods = {"C-SG-AND": csg_and, "CE-AND": ce_and, "C-SG-OR": csg_or,
                  "CE-OR(w_a)": ce_or,
                  "CE-OR(w_f)": lambda L, seed=0: ce_or(L, seed, weighting="f"),
                  "CE-OR-B": ce_or_b}
    for name, (paths, labs) in sets.items():
        layers = load_layers(paths)
        label_sets = {k: load_labels(v) for k, v in labs.items()} or {"none": None}
        G[name], C[name] = {}, {}
        for lk, truth in label_sets.items():
            g = {"C-SG-OR": csg_or, "C-SG-AND": csg_and, "multimod": multimod}
            for lam in LAMBDAS:
                g[f"WL-Merge(lam={lam})"] = (lambda L, seed=0, lam=lam: wlmerge(L, seed, lam))
            G[name][lk] = {m: run_method(f, layers, truth) for m, f in g.items()}
            G[name][lk]["split"] = lambda_split(layers, truth)
            G[name][lk]["WL-Merge(lam=0,cov)"] = run_method(
                lambda L, seed=0: wlmerge(L, seed, 0.0, True), layers, truth)
            C[name][lk] = {m: run_method(f, layers, truth) for m, f in ce_methods.items()}
            mm = multinet_methods(paths)
            for m, f in mm.items():
                C[name][lk]["multinet:" + m] = run_method(f, layers, truth,
                                                        seeds=range(5))
            C[name][lk]["agreement"] = {
                "CE-AND~C-SG-AND": agreement(ce_and, csg_and, layers),
                "CE-OR~C-SG-OR": agreement(ce_or, csg_or, layers),
                "CE-OR-B~C-SG-OR": agreement(ce_or_b, csg_or, layers)}
            print(name, lk, "xong group + ce")
        G[name]["wl_weights"] = {"base": wl_weights(layers)[0],
                                 "cov": wl_weights(layers, use_cov=True)[0],
                                 "coverage": wl_weights(layers)[1]}
        # E8: nhieu theo tung lop (Lazega: nhan van phong; AUCS: lop 0, 2, 4)
        t_noise = label_sets.get("office")
        C[name]["noise"] = {}
        for idx in (range(len(layers)) if name == "Lazega" else (0, 2, 4)):
            for p in (0.3, 0.7, 1.0):
                noisy = corrupt(layers, idx, p, seed=1000)
                for m, f in (("C-SG-OR", csg_or), ("CE-OR", ce_or), ("CE-OR-B", ce_or_b)):
                    C[name]["noise"][f"layer{idx}|p={p}|{m}"] = run_method(f, noisy, t_noise)
        print(name, "xong noise")
    C["bridge"] = bridge_experiment()
    C["time"] = {}
    for n in (500, 1000, 2000, 4000):
        lay, _ = planted(n, 3, max(2, n // 100), seed=n)
        row = {}
        t = time.perf_counter(); parts = layer_partitions(lay, 0); row["t_layers"] = time.perf_counter() - t
        for nm, fn in (("C-SG-OR", lambda: csg_or(lay, 0)),
                       ("CE-OR_agg", lambda: ce_or(lay, 0, parts=parts)),
                       ("CE-OR-B_agg", lambda: ce_or_b(lay, 0, parts=parts)),
                       ("multimod", lambda: multimod(lay, 0))):
            t = time.perf_counter(); fn(); row[nm] = time.perf_counter() - t
        C["time"][str(n)] = row
    for path, obj in ((out_group, G), (out_c, C)):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=1)
        print("da ghi", path)


# ------------------------------------------------------------------ che do chay
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("mode", choices=["group", "ce", "noise", "time", "split", "cov", "bridge", "all"])
    ap.add_argument("--data", help="thu muc data (che do all)")
    ap.add_argument("--layers", nargs="+")
    ap.add_argument("--labels")
    ap.add_argument("--out")
    ap.add_argument("--results", default=".", help="thu muc ghi results_group.json, results_C.json (che do all)")
    ap.add_argument("--noisy-layer", type=int, default=0, help="E8: chi so lop bi thay")
    ap.add_argument("--ps", nargs="+", type=float, default=[0.3, 0.7, 1.0], help="E8")
    ap.add_argument("--ns", nargs="+", type=int, default=[500, 1000, 2000, 4000], help="E9")
    ap.add_argument("--nlayers", type=int, default=3, help="E9: so lop")
    ap.add_argument("--no-multimod", action="store_true", help="E9: bo multimod cho nhanh")
    a = ap.parse_args()
    results = {}

    if a.mode == "all":
        os.makedirs(a.results, exist_ok=True)
        run_all(a.data, os.path.join(a.results, "results_group.json"), os.path.join(a.results, "results_C.json"))
        return
    if a.mode == "bridge":
        results = bridge_experiment()
    if a.mode in ("group", "ce", "noise", "split", "cov"):
        layers = load_layers(a.layers)
        truth = load_labels(a.labels) if a.labels else None
        print(f"{len(layers)} lop, {layers[0].number_of_nodes()} dinh, "
              f"canh/lop: {[g.number_of_edges() for g in layers]}")

    if a.mode == "group":
        methods = {"C-SG-OR": csg_or, "C-SG-AND": csg_and, "multimod": multimod}
        for lam in LAMBDAS:
            methods[f"WL-Merge(lam={lam})"] = (lambda L, seed=0, lam=lam: wlmerge(L, seed, lam))
        for name, fn in methods.items():
            results[name] = run_method(fn, layers, truth)
            show(name, results[name])

    elif a.mode == "ce":
        methods = {"C-SG-AND": csg_and, "CE-AND": ce_and, "C-SG-OR": csg_or,
                   "CE-OR(w_a)": ce_or,
                   "CE-OR(w_f)": lambda L, seed=0: ce_or(L, seed, weighting="f"),
                   "CE-OR-B": ce_or_b}
        methods.update({f"multinet:{k}": v for k, v in multinet_methods(a.layers).items()})
        for name, fn in methods.items():
            results[name] = run_method(fn, layers, truth)
            show(name, results[name])
        results["agreement"] = {
            "CE-AND~C-SG-AND": agreement(ce_and, csg_and, layers),
            "CE-OR~C-SG-OR": agreement(ce_or, csg_or, layers),
            "CE-OR-B~C-SG-OR": agreement(ce_or_b, csg_or, layers)}
        print("agreement:", results["agreement"])

    elif a.mode == "split":
        results = lambda_split(layers, truth)
        print("lambda chon:", results["best_lambda"], {k: round(v, 4) for k, v in results["selection_Qbar"].items()})
        show("WL-Merge(chon)", results["report"])

    elif a.mode == "cov":
        for use_cov in (False, True):
            w, c = wl_weights(layers, 0, 0.0, use_cov)
            print("use_cov", use_cov, "w_l =", [round(x, 3) for x in w], "do phu =", [round(x, 2) for x in c])
            results[f"use_cov={use_cov}"] = run_method(lambda L, seed=0: wlmerge(L, seed, 0.0, use_cov), layers, truth)
            show(f"WL-Merge(use_cov={use_cov})", results[f"use_cov={use_cov}"])

    elif a.mode == "noise":                      # E8
        methods = {"C-SG-OR": csg_or, "CE-OR": ce_or, "CE-OR-B": ce_or_b}
        for p in a.ps:
            noisy = corrupt(layers, a.noisy_layer, p, seed=1000)
            for name, fn in methods.items():
                key = f"p={p}|{name}"
                results[key] = run_method(fn, noisy, truth)
                show(key, results[key])

    elif a.mode == "time":                       # E9
        for n in a.ns:
            k = max(2, n // 100)
            layers, truth = planted(n, a.nlayers, k, seed=n)
            row = {}
            t = time.perf_counter(); parts = layer_partitions(layers, 0)
            row["t_layers"] = time.perf_counter() - t
            for name, fn in (("C-SG-OR", lambda: csg_or(layers, 0)),
                             ("CE-OR_agg", lambda: ce_or(layers, 0, parts=parts)),
                             ("CE-OR-B_agg", lambda: ce_or_b(layers, 0, parts=parts))):
                t = time.perf_counter(); fn(); row[name] = time.perf_counter() - t
            row["CE-OR_total"] = row["t_layers"] + row["CE-OR_agg"]
            row["CE-OR-B_total"] = row["t_layers"] + row["CE-OR-B_agg"]
            if not a.no_multimod:
                t = time.perf_counter(); multimod(layers, 0); row["multimod"] = time.perf_counter() - t
            results[str(n)] = row
            print(n, {k_: round(v, 3) for k_, v in row.items()})

    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=1)
        print("da ghi", a.out)


if __name__ == "__main__":
    main()
