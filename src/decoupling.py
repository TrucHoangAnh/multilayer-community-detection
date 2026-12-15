"""decoupling.py - CE-AND, CE-OR, CE-OR-B (phan bo sung cua nhom).

Y tuong (network decoupling):
  1. Tach mang da lop thanh tung lop, chay Louvain (comm) tren moi lop.
  2. Moi dinh co "vec-to cong dong" (community vector) = bo nhan cong dong o cac lop.
     Cac dinh co cung vec-to tao thanh mot nhom (sieu dinh) -> phan hoach CV-AND.
  3. Dung do thi meta: dinh = nhom; trong so
        w(A,A) = |I_A|                 (cac canh noi bo nhom A)
        w(A,B) = |E_AB| + beta*|B_AB|  (E_AB: canh khong phai canh cau; B_AB: canh cau)
     Canh cau = canh co hai dau mut o cong dong KHAC NHAU o moi lop.
     beta = 0 -> CE-AND / CE-OR (bo canh cau, theo Bo de 3.1/3.2 cua Santra va cs.)
     beta > 0 -> CE-OR-B (cai tien cua nhom); beta chon tren luoi bang modularity
     tren mang OR, KHONG dung nhan.
  4. Louvain tren do thi meta, roi mo rong ve cac dinh goc.

Moi ham tra ve (partition: dict dinh -> nhan, info: dict).
"""
import networkx as nx

BETAS = (0.0, 0.25, 0.5, 0.75, 1.0)


# ---------------------------------------------------------------- co ban
def comm(G, seed=0, weight=None):
    """Louvain cua networkx; dung chung cho moi phuong phap de so sanh cong bang."""
    if G.number_of_nodes() == 0:
        return []
    return [set(c) for c in
            nx.community.louvain_communities(G, weight=weight, seed=seed)]


def to_labels(communities):
    return {v: k for k, c in enumerate(communities) for v in c}


def union_graph(layers):
    """Mang OR: canh co o it nhat mot lop."""
    G = nx.Graph()
    G.add_nodes_from(layers[0].nodes())
    for g in layers:
        G.add_edges_from(g.edges())
    return G


def intersection_graph(layers):
    """Mang AND: canh co o moi lop."""
    G = nx.Graph()
    G.add_nodes_from(layers[0].nodes())
    G.add_edges_from(e for e in layers[0].edges()
                     if all(g.has_edge(*e) for g in layers[1:]))
    return G


def layer_partitions(layers, seed=0):
    """Buoc tach lop: Louvain rieng tung lop. Tra ve list cac dict dinh -> nhan."""
    return [to_labels(comm(g, seed)) for g in layers]


def cv_groups(parts, nodes):
    """Nhom cac dinh co cung vec-to cong dong. Tra ve dict dinh -> id nhom."""
    ids, out = {}, {}
    for v in nodes:
        key = tuple(p[v] for p in parts)
        out[v] = ids.setdefault(key, len(ids))
    return out


# ------------------------------------------------------------- do thi meta
def meta_graph(edge_graph, parts, group, beta=0.0, weighting="a"):
    """Do thi meta tren cac nhom.

    edge_graph : mang dung de dem canh (OR hoac AND)
    weighting  : 'a' = so canh tuyet doi (w_a); 'f' = ti le theo so cap dinh (w_f)
    """
    size = {}
    for g in group.values():
        size[g] = size.get(g, 0) + 1
    M = nx.Graph()
    M.add_nodes_from(size)
    acc = {}
    for u, v in edge_graph.edges():
        gu, gv = group[u], group[v]
        if gu == gv:
            w = 1.0
        else:
            bridge = all(p[u] != p[v] for p in parts)
            w = beta if bridge else 1.0
            if w == 0.0:
                continue
        key = (gu, gv) if gu <= gv else (gv, gu)
        acc[key] = acc.get(key, 0.0) + w
    for (a, b), w in acc.items():
        if weighting == "f":
            pairs = size[a] * (size[a] - 1) / 2 if a == b else size[a] * size[b]
            if pairs == 0:
                continue
            w = w / pairs
        M.add_edge(a, b, weight=w)
    return M


def _expand(meta_comms, group, nodes):
    lab = to_labels(meta_comms)
    return {v: lab[group[v]] for v in nodes}


def _run(edge_graph, layers, seed, beta, weighting, parts=None):
    nodes = list(layers[0].nodes())
    if parts is None:
        parts = layer_partitions(layers, seed)
    group = cv_groups(parts, nodes)
    M = meta_graph(edge_graph, parts, group, beta, weighting)
    return _expand(comm(M, seed, weight="weight"), group, nodes), group


# ------------------------------------------------------------ 3 phuong phap
def ce_and(layers, seed=0, weighting="a", parts=None):
    """CE-AND: do thi meta tren mang AND, bo canh cau."""
    part, group = _run(intersection_graph(layers), layers, seed, 0.0, weighting, parts)
    return part, {"n_groups": len(set(group.values()))}


def ce_or(layers, seed=0, weighting="a", parts=None):
    """CE-OR: do thi meta tren mang OR, bo canh cau (beta = 0)."""
    part, group = _run(union_graph(layers), layers, seed, 0.0, weighting, parts)
    return part, {"n_groups": len(set(group.values()))}


def ce_or_b(layers, seed=0, betas=BETAS, weighting="a", parts=None):
    """CE-OR-B: giu canh cau voi trong so beta; chon beta bang modularity tren mang OR."""
    G = union_graph(layers)
    nodes = list(layers[0].nodes())
    if parts is None:
        parts = layer_partitions(layers, seed)       # dung chung cho moi beta
    group = cv_groups(parts, nodes)
    best = None
    for b in betas:
        M = meta_graph(G, parts, group, b, weighting)
        part = _expand(comm(M, seed, weight="weight"), group, nodes)
        cs = {}
        for v, c in part.items():
            cs.setdefault(c, set()).add(v)
        q = nx.community.modularity(G, list(cs.values())) if G.number_of_edges() else 0.0
        if best is None or q > best[0] + 1e-12:
            best = (q, b, part)
    return best[2], {"beta": best[1], "Q_or": best[0],
                     "n_groups": len(set(group.values()))}
