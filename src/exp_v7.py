"""exp_v7.py - Thi nghiem E6-E9 cho CE-AND, CE-OR, CE-OR-B (ban V7).

Cach chay (tu thu muc goc cua kho):
    python src/exp_v7.py all          # E6, E7, E8, E9 -> results/v7_*.json
    python src/exp_v7.py e6|e7|e8|e9  # tung thi nghiem

E6  Hai mang that (AUCS, Lazega), 20 seed. CE-AND, CE-OR (w_a, w_f), CE-OR-B, bon cau hinh
    beta x khuyen (tach rieng tac dung cua canh cau va khuyen), C-SG-AND, C-SG-OR,
    modularity da lop. Do: dong thuan (NMI voi C-SG cung phep toan), NMI/ARI voi nhan
    van phong va linh vuc (Lazega), Qbar, do on dinh S.
E7  Mang SBM 2 lop, 1000 nut, 10 nhom; p_out tang dan. 20 mang kiem tra (seed 0-19) moi muc,
    beta* chon tren 3 mang rieng (seed 100-102) theo modularity tren mang OR.
    NMI voi nhan sinh; Wilcoxon ghep cap theo mang, hieu chinh Holm.
E8  Thay ti le p canh cua MOT lop (moi lop lan luot), 10 mau nhieu doc lap moi cau hinh,
    dung chung cho moi phuong phap; moi mau chay 5 seed Louvain.
E9  Mang 3 lop, n = 500..4000; moi phuong phap do 10 lan, thoi gian toan bo quy trinh
    (gom COMM tren tung lop); bao cao trung vi va khoang tu phan vi.
"""
import itertools, json, os, platform, sys, time
from pathlib import Path
import numpy as np
import networkx as nx
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
from decoupling import (layer_partitions, union_graph, internal_union, ce_and, ce_or,
                        ce_or_b, _parts_group, meta_graph, comm, _expand, BETAS)
from exp_group import (load_layers, load_labels, nmi, ari, csg_or, csg_and, multimod,
                       mean_layer_modularity, sbm_layers, planted, corrupt, to_cover)

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results"
SEEDS = range(20)


def data_sets():
    d = ROOT / "data"
    aucs = sorted((d / "AUCS").glob("AUCS_layer*.txt"))
    laz = sorted((d / "Lazega").glob("Lazega_layer*.txt"))
    return {
        "AUCS": (load_layers([str(p) for p in aucs]), {}),
        "Lazega": (load_layers([str(p) for p in laz]),
                   {"office": load_labels(str(d / "Lazega/Lazega_labels_office.txt")),
                    "practice": load_labels(str(d / "Lazega/Lazega_labels_practice.txt"))}),
    }


def fixed(beta, loops, weighting="a"):
    """CE-OR-B voi beta va khuyen co dinh (khong chon beta)."""
    def f(layers, seed=0, parts=None):
        nodes, parts, group = _parts_group(layers, seed, parts)
        M = meta_graph(union_graph(layers), internal_union(layers, parts), group,
                       beta, weighting, loops)
        return _expand(comm(M, seed, weight="weight"), group, nodes)
    return f


def lab(out):
    return out[0] if isinstance(out, tuple) else out


def holm(ps):
    """Hieu chinh Holm cho danh sach p (giu thu tu)."""
    m = len(ps)
    order = sorted(range(m), key=lambda i: ps[i])
    adj, run = [0.0] * m, 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * ps[i]))
        adj[i] = run
    return adj


def wtest(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if np.allclose(a, b):
        return 1.0
    try:
        return float(wilcoxon(a, b).pvalue)
    except ValueError:
        return 1.0


def stability(parts, nodes):
    v = [nmi(x, y, nodes) for x, y in itertools.combinations(parts, 2)]
    return float(np.mean(v)) if v else 1.0


def ms(x):
    x = np.asarray(x, dtype=float)
    return {"mean": float(x.mean()), "sd": float(x.std(ddof=1)) if len(x) > 1 else 0.0}


# ----------------------------------------------------------------------------- E6
def e6():
    methods = {
        "C-SG-AND": csg_and, "C-SG-OR": csg_or, "CE-AND": ce_and,
        "CE-OR(w_a)": ce_or,
        "CE-OR(w_f)": lambda L, seed=0, parts=None: ce_or(L, seed, "f", parts),
        "CE-OR-B": ce_or_b,
        "b0_loop0": fixed(0.0, False), "b0_loop1": fixed(0.0, True),
        "b1_loop0": fixed(1.0, False), "b1_loop1": fixed(1.0, True),
        "MultiMod": multimod,
    }
    uses_parts = {"CE-AND", "CE-OR(w_a)", "CE-OR(w_f)", "CE-OR-B",
                  "b0_loop0", "b0_loop1", "b1_loop0", "b1_loop1"}
    res = {}
    for name, (layers, labels) in data_sets().items():
        nodes = list(layers[0].nodes())
        P = {m: [] for m in methods}
        betas = []
        for s in SEEDS:
            parts = layer_partitions(layers, s)      # moi phuong phap CE dung chung
            for m, f in methods.items():
                out = f(layers, seed=s, parts=parts) if m in uses_parts else f(layers, seed=s)
                if m == "CE-OR-B":
                    betas.append(out[1]["beta"])
                P[m].append(lab(out))
        r = {}
        for m, parts_m in P.items():
            row = {"ncomm": ms([len(set(p.values())) for p in parts_m]),
                   "Qbar": ms([mean_layer_modularity(p, layers) for p in parts_m]),
                   "S": stability(parts_m, nodes)}
            ref = "C-SG-AND" if m == "CE-AND" else "C-SG-OR"
            if m not in ("C-SG-AND", "C-SG-OR", "MultiMod"):
                row["agree"] = ms([nmi(a, b, nodes) for a, b in zip(parts_m, P[ref])])
            for lk, t in labels.items():
                tt = {v: t.get(v, "?" + v) for v in nodes}
                row["NMI_" + lk] = ms([nmi(p, tt, nodes) for p in parts_m])
                row["ARI_" + lk] = ms([ari(p, tt, nodes) for p in parts_m])
            r[m] = row
        r["CE-OR-B"]["beta"] = ms(betas)
        r["CE-OR-B"]["beta_values"] = betas
        # thong ke canh (seed 0)
        parts0 = layer_partitions(layers, 0)
        G = union_graph(layers)
        I = internal_union(layers, parts0)
        r["_edges_seed0"] = {"or_edges": G.number_of_edges(), "internal": len(I),
                             "bridge_fraction": 1 - len(I) / G.number_of_edges()}
        res[name] = r
        print("E6", name, {m: round(r[m].get("agree", {"mean": 1})["mean"], 3) for m in methods})
    return res


# ----------------------------------------------------------------------------- E7
def e7(p_outs=(0.002, 0.005, 0.01, 0.015, 0.02, 0.025, 0.03), seeds=SEEDS,
       val_seeds=(100, 101, 102), n=1000, k=10, L=2, p_in=0.1):
    res = {}
    allp, keys = [], []
    for po in p_outs:
        qs = {b: [] for b in BETAS}
        for vs in val_seeds:
            lay, _ = sbm_layers(n, k, L, p_in, po, seed=vs)
            parts = layer_partitions(lay, 0)
            G = union_graph(lay)
            for b in BETAS:
                part, _ = ce_or_b(lay, 0, betas=(b,), parts=parts)
                qs[b].append(nx.community.modularity(G, to_cover(part)))
        beta_star = max(BETAS, key=lambda b: (np.mean(qs[b]), -b))
        M = ("C-SG-OR", "CE-OR", "CE-OR-B(auto)", "CE-OR-B(beta*)",
             "b0_loop1", "b1_loop0", "b1_loop1")
        rows = {m: [] for m in M}
        frac, betas = [], []
        for s in seeds:
            lay, truth = sbm_layers(n, k, L, p_in, po, seed=s)
            nodes = list(lay[0].nodes())
            parts = layer_partitions(lay, s)
            I = internal_union(lay, parts)
            frac.append(1 - len(I) / union_graph(lay).number_of_edges())
            auto, info = ce_or_b(lay, s, parts=parts)
            betas.append(info["beta"])
            out = {"C-SG-OR": csg_or(lay, s), "CE-OR": ce_or(lay, s, parts=parts)[0],
                   "CE-OR-B(auto)": auto,
                   "CE-OR-B(beta*)": ce_or_b(lay, s, betas=(beta_star,), parts=parts)[0],
                   "b0_loop1": fixed(0.0, True)(lay, s, parts),
                   "b1_loop0": fixed(1.0, False)(lay, s, parts),
                   "b1_loop1": fixed(1.0, True)(lay, s, parts)}
            for m, p in out.items():
                rows[m].append(nmi(p, truth, nodes))
        r = {"bridge_fraction": float(np.mean(frac)), "beta_star": beta_star,
             "beta_auto": betas, "val_Q": {str(b): float(np.mean(v)) for b, v in qs.items()},
             "NMI": {m: ms(v) for m, v in rows.items()}, "raw": rows}
        for other in ("CE-OR", "C-SG-OR"):
            d = np.array(rows["CE-OR-B(auto)"]) - np.array(rows[other])
            r.setdefault("tests", {})[other] = {"p_raw": wtest(rows["CE-OR-B(auto)"], rows[other]),
                                                "mean_diff": float(d.mean()),
                                                "n_nonzero": int((np.abs(d) > 1e-12).sum())}
            allp.append(r["tests"][other]["p_raw"]); keys.append((str(po), other))
        res[str(po)] = r
        print("E7", po, "beta*", beta_star, {m: round(v["mean"], 4) for m, v in r["NMI"].items()})
    for (po, other), p in zip(keys, holm(allp)):
        res[po]["tests"][other]["p_holm"] = p
    res["_holm_family"] = len(allp)
    return res


# ----------------------------------------------------------------------------- E8
def e8(ps=(0.3, 0.7, 1.0), samples=10, seeds=range(5)):
    methods = {"C-SG-OR": csg_or, "CE-OR": ce_or, "CE-OR-B": ce_or_b}
    res = {}
    for name, (layers, labels) in data_sets().items():
        nodes = list(layers[0].nodes())
        office = labels.get("office")
        off = {v: office.get(v, "?" + v) for v in nodes} if office else None
        clean = {m: {s: lab(f(layers, seed=s)) for s in seeds} for m, f in methods.items()}
        r = {"clean": {}}
        for m in methods:
            cp = [clean[m][s] for s in seeds]
            r["clean"][m] = {"S_seed": stability(cp, nodes)}
            if off:
                r["clean"][m]["NMI_office"] = ms([nmi(p, off, nodes) for p in cp])["mean"]
        for p in ps:
            acc = {m: {"NMI_clean": [], "S_seed": [], "S_noise": [], "NMI_office": []}
                   for m in methods}
            loss = []
            for li in range(len(layers)):
                parts_ms = {m: [[None] * len(seeds) for _ in range(samples)] for m in methods}
                for j in range(samples):
                    noisy = corrupt(layers, li, p, seed=10000 * (li + 1) + 100 * int(p * 10) + j)
                    old = {frozenset(e) for e in layers[li].edges()}
                    new = {frozenset(e) for e in noisy[li].edges()}
                    loss.append(len(old - new) / max(len(old), 1))
                    for m, f in methods.items():
                        for si, s in enumerate(seeds):
                            part = lab(f(noisy, seed=s))
                            parts_ms[m][j][si] = part
                            acc[m]["NMI_clean"].append(nmi(part, clean[m][s], nodes))
                            if off:
                                acc[m]["NMI_office"].append(nmi(part, off, nodes))
                for m in methods:
                    acc[m]["S_seed"] += [stability(parts_ms[m][j], nodes) for j in range(samples)]
                    acc[m]["S_noise"] += [stability([parts_ms[m][j][si] for j in range(samples)],
                                                    nodes) for si in range(len(seeds))]
            r[str(p)] = {m: {k: (ms(v) if v else None) for k, v in a.items()}
                         for m, a in acc.items()}
            r[str(p)]["_actual_loss"] = float(np.mean(loss))
            print("E8", name, p, {m: round(r[str(p)][m]["NMI_clean"]["mean"], 3) for m in methods})
        r["_samples"] = samples * len(layers) * len(ps)
        res[name] = r
    return res


# ----------------------------------------------------------------------------- E9
def e9(sizes=(500, 1000, 2000, 4000), repeats=10):
    def t_csg(lay):
        return csg_or(lay, 0)

    def t_ceor(lay):
        return ce_or(lay, 0)            # gom COMM tren tung lop

    def t_ceorb(lay):
        return ce_or_b(lay, 0)

    def t_mm(lay):
        return multimod(lay, 0)

    M = {"C-SG-OR": t_csg, "CE-OR": t_ceor, "CE-OR-B": t_ceorb, "MultiMod": t_mm}
    warm, _ = planted(300, 3, 3, seed=1)
    for f in M.values():
        f(warm)
    res = {}
    for n in sizes:
        lay, _ = planted(n, 3, max(2, n // 100), seed=n)
        times = {m: [] for m in M}
        order = list(M)
        for rep in range(repeats):
            for m in order[rep % len(order):] + order[:rep % len(order)]:
                t = time.perf_counter(); M[m](lay); times[m].append(time.perf_counter() - t)
        res[str(n)] = {m: {"median": float(np.median(v)), "q1": float(np.percentile(v, 25)),
                           "q3": float(np.percentile(v, 75)), "raw": v} for m, v in times.items()}
        print("E9", n, {m: round(v["median"], 3) for m, v in res[str(n)].items()})
    import scipy
    res["_env"] = {"python": platform.python_version(), "networkx": nx.__version__,
                   "numpy": np.__version__, "scipy": scipy.__version__,
                   "os": platform.platform(), "cpu": platform.processor() or platform.machine(),
                   "repeats": repeats, "graph": "planted, k=n//100, d_in=10, d_out=2, 3 lop"}
    return res


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    jobs = {"e6": e6, "e7": e7, "e8": e8, "e9": e9}
    for k in (jobs if which == "all" else [which]):
        t0 = time.time()
        r = jobs[k]()
        json.dump(r, open(OUT / f"v7_{k}.json", "w", encoding="utf-8"), ensure_ascii=False,
                  indent=1, default=float)
        print(k, "xong", round(time.time() - t0, 1), "s")
