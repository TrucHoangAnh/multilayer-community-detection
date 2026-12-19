"""decoupling.py (V7) - CE-AND, CE-OR, CE-OR-B.

Y tuong (tach lop, network decoupling):
  1. Chay Louvain (COMM) rieng tren tung lop -> phan hoach P_l.
  2. Canh noi cua lop l: I_l = {(u,v) thuoc E_l va P_l[u] = P_l[v]}.
     Canh phai TON TAI va hai dau CUNG cong dong TRONG CHINH lop l.
  3. CE-AND (Algorithm 5 cua Santra va cs.): thanh phan lien thong cua giao cac I_l
     -> sieu nut (metanode); nut con lai la sieu nut don.
  4. CE-OR (Algorithm 6): giua hai sieu nut khac nhau chi giu canh thuoc hop cac I_l;
     trong so w_a = so canh (hoac w_f = so canh / (|V_A| |V_B|)); Louvain tren do thi meta.
  5. CE-OR-B (cai tien cua nhom): canh OR con lai giua hai sieu nut ("canh cau",
     khong la canh noi o lop nao chua no) duoc giu voi trong so beta:
        w(A,B) = |E_AB| + beta * |B_AB|
     khuyen w(A,A) = so canh OR ben trong A (giu mat do sieu nut).
     beta chon trong luoi BETAS bang modularity tren mang OR, KHONG dung nhan.
     Tham so loops tach rieng tac dung cua khuyen (mac dinh: bat khi beta > 0).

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
    """(Giu lai de tham khao) Nhom cac dinh co cung vec-to cong dong (CV-AND)."""
    ids, out = {}, {}
    for v in nodes:
        key = tuple(p[v] for p in parts)
        out[v] = ids.setdefault(key, len(ids))
    return out


def _internal(g, p):
    """Canh noi bo cong dong (intra-community) cua mot lop."""
    return {frozenset((u, v)) for u, v in g.edges() if u != v and p[u] == p[v]}


def ce_and_groups(layers, parts, nodes):
    """CE-AND theo Santra va cs. (Algorithm 5): giao cac canh noi bo cong dong cua MOI lop,
    roi lay thanh phan lien thong lam cong dong; dinh con lai la cong dong don.
    Tra ve dict dinh -> id nhom."""
    common = None
    for g, p in zip(layers, parts):
        I = _internal(g, p)
        common = I if common is None else common & I
    H = nx.Graph()
    H.add_nodes_from(nodes)
    H.add_edges_from(tuple(e) for e in common)
    out = {}
    for k, c in enumerate(nx.connected_components(H)):
        for v in c:
            out[v] = k
    return out


def internal_union(layers, parts):
    """Hop cac tap canh noi I_l cua moi lop (moi cap vo huong tinh mot lan)."""
    if len(layers) != len(parts):
        raise ValueError("Can mot phan hoach cho moi lop")
    out = set()
    for g, p in zip(layers, parts):
        out |= _internal(g, p)
    return out


# ------------------------------------------------------------- do thi meta
def meta_graph(edge_graph, internal, group, beta=0.0, weighting="a", loops=None):
    """Do thi meta tren cac sieu nut CE-AND.

    edge_graph : mang OR (dung de dem canh)
    internal   : internal_union(layers, parts)
    Canh giua hai sieu nut khac nhau:
      - thuoc internal (canh noi o it nhat mot lop co canh do) -> trong so 1
      - con lai (canh cau)                                    -> trong so beta
    Canh trong cung sieu nut -> khuyen trong so 1, chi them khi loops = True.
    loops = None: bat khi beta > 0 (CE-OR-B mac dinh); beta = 0, loops = False -> CE-OR.
    weighting: 'a' = w_a (so canh); 'f' = w_f = so canh / (|V_A| |V_B|)."""
    if loops is None:
        loops = beta > 0
    size = {}
    for g in group.values():
        size[g] = size.get(g, 0) + 1
    M = nx.Graph()
    M.add_nodes_from(size)
    acc = {}
    for u, v in edge_graph.edges():
        if u == v:
            continue
        gu, gv = group[u], group[v]
        if gu == gv:
            if not loops:
                continue
            w = 1.0
        else:
            w = 1.0 if frozenset((u, v)) in internal else beta
            if w == 0.0:
                continue
        key = (gu, gv) if gu <= gv else (gv, gu)
        acc[key] = acc.get(key, 0.0) + w
    for (a, b), w in acc.items():
        if weighting == "f":
            w = w / (size[a] * size[b])
        M.add_edge(a, b, weight=w)
    return M


def _expand(meta_comms, group, nodes):
    lab = to_labels(meta_comms)
    return {v: lab[group[v]] for v in nodes}


def _parts_group(layers, seed, parts):
    nodes = list(layers[0].nodes())
    if parts is None:
        parts = layer_partitions(layers, seed)
    return nodes, parts, ce_and_groups(layers, parts, nodes)


# ------------------------------------------------------------ 3 phuong phap
def ce_and(layers, seed=0, weighting="a", parts=None):
    """CE-AND (Algorithm 5 cua [2]): thanh phan lien thong cua giao cac canh noi bo
    cong dong o moi lop. Khong chay lai Louvain."""
    nodes, parts, group = _parts_group(layers, seed, parts)
    return dict(group), {"n_groups": len(set(group.values()))}


def ce_or(layers, seed=0, weighting="a", parts=None):
    """CE-OR (Algorithm 6 cua [2]): metanode = cong dong CE-AND; metaedge = canh noi bo
    cong dong (cung lop co canh) giua hai metanode; bo canh cau va khuyen; Louvain tren do thi meta."""
    nodes, parts, group = _parts_group(layers, seed, parts)
    M = meta_graph(union_graph(layers), internal_union(layers, parts), group, 0.0, weighting, False)
    return _expand(comm(M, seed, weight="weight"), group, nodes), {"n_groups": len(set(group.values()))}


def ce_or_b(layers, seed=0, betas=BETAS, weighting="a", parts=None, loops=None):
    """CE-OR-B (cai tien cua nhom): giu canh cau voi trong so beta, them khuyen giu mat do;
    chon beta bang modularity tren mang OR (khong dung nhan). beta = 0 va loops = False -> CE-OR."""
    G = union_graph(layers)
    nodes, parts, group = _parts_group(layers, seed, parts)
    internal = internal_union(layers, parts)
    best = None
    for b in betas:
        M = meta_graph(G, internal, group, b, weighting, loops)
        part = _expand(comm(M, seed, weight="weight"), group, nodes)
        cs = {}
        for v, c in part.items():
            cs.setdefault(c, set()).add(v)
        q = nx.community.modularity(G, list(cs.values())) if G.number_of_edges() else 0.0
        if best is None or q > best[0] + 1e-12:
            best = (q, b, part)
    return best[2], {"beta": best[1], "Q_or": best[0],
                     "n_groups": len(set(group.values()))}
