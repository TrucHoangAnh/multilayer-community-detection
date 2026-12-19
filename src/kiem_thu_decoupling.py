"""kiem_thu_decoupling.py - kiem thu nho cho decoupling.py (V7).

Chay: python src/kiem_thu_decoupling.py   (tu thu muc goc cua kho)
1. Canh noi phai xet trong CUNG mot lop (vi du AUCS, hat giong 0, cap 2-21).
2. beta = 0, tat khuyen cho cung ket qua voi CE-OR.
3. beta = 1, bat khuyen, w_a: tong trong so do thi meta = so canh mang OR.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from decoupling import (layer_partitions, internal_union, union_graph, meta_graph,
                        _parts_group, ce_or, ce_or_b)
from exp_group import load_layers

ROOT = Path(__file__).resolve().parent.parent
layers = load_layers([str(p) for p in sorted((ROOT / 'data/AUCS').glob('AUCS_layer*.txt'))])
parts = layer_partitions(layers, 0)
I = internal_union(layers, parts)

# 1. cap 2-21
assert not layers[0].has_edge('2', '21') and parts[0]['2'] == parts[0]['21']
assert layers[4].has_edge('2', '21') and parts[4]['2'] != parts[4]['21']
assert frozenset(('2', '21')) not in I
G = union_graph(layers)
wrong = sum(1 for u, v in G.edges() if not all(p[u] != p[v] for p in parts))
assert len(I) == 274 and wrong == 288, (len(I), wrong)

# 2. beta = 0, tat khuyen == CE-OR
for s in range(5):
    a = ce_or(layers, s)[0]
    b = ce_or_b(layers, s, betas=(0.0,), loops=False)[0]
    assert a == b

# 3. beta = 1, bat khuyen, w_a: tong trong so = so canh OR
nodes, parts0, group = _parts_group(layers, 0, None)
M = meta_graph(G, internal_union(layers, parts0), group, 1.0, 'a', True)
assert abs(M.size(weight='weight') - G.number_of_edges()) < 1e-9

print('PASS: 3 kiem thu (canh noi cung lop; beta=0 == CE-OR; tong trong so beta=1)')
