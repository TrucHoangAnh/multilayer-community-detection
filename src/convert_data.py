"""convert_data.py - tach du lieu multiplex (dinh dang CoMuNeLab) thanh tung lop.

Dau vao  (--src): thu muc Dataset/ gom AUCS/ va Lazega_Law-Firm/ (tai tu kho CoMuNeLab,
                  moi bo co *_multiplex.edges, *_layers.txt, *_nodes.txt)
Dau ra   (--dst): thu muc data/ gom
    AUCS/AUCS_layer<k>_<ten lop>.txt        moi dong "u v"
    Lazega/Lazega_layer<k>_<ten lop>.txt
    Lazega/Lazega_labels_office.txt         "dinh nhan" (cot nodeOffice)
    Lazega/Lazega_labels_practice.txt       "dinh nhan" (cot nodePractice)
Dinh dang *_multiplex.edges: "lop u v trong_so". AUCS khong co nhan chuan.
Vi du: python convert_data.py --src D:\\SNA\\Dataset --dst D:\\SNA\\data
"""
import argparse, collections, os


def read_layers(path):
    names = {}
    for line in open(path, encoding="utf-8").read().splitlines()[1:]:
        t = line.split()
        if len(t) >= 2:
            names[t[0]] = t[1]
    return names


def split_layers(edges, layers, outdir, prefix):
    names = read_layers(layers)
    per = collections.defaultdict(list)
    for line in open(edges, encoding="utf-8"):
        t = line.split()
        if len(t) >= 3:
            per[t[0]].append((t[1], t[2]))
    os.makedirs(outdir, exist_ok=True)
    for k in sorted(per, key=int):
        with open(os.path.join(outdir, f"{prefix}_layer{k}_{names[k]}.txt"), "w", encoding="utf-8") as f:
            f.write("".join(f"{u} {v}\n" for u, v in per[k]))
        print(prefix, names[k], len(per[k]), "dong")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    a = ap.parse_args()
    s = os.path.join(a.src, "AUCS")
    split_layers(os.path.join(s, "CS-Aarhus_multiplex.edges"), os.path.join(s, "CS-Aarhus_layers.txt"),
                 os.path.join(a.dst, "AUCS"), "AUCS")
    s = os.path.join(a.src, "Lazega_Law-Firm")
    if not os.path.isdir(s):                      # bo cuc cua kho GitHub: data/Lazega
        s = os.path.join(a.src, "Lazega")
    split_layers(os.path.join(s, "Lazega-Law-Firm_multiplex.edges"),
                 os.path.join(s, "Lazega-Law-Firm_layers.txt"), os.path.join(a.dst, "Lazega"), "Lazega")
    rows = [l.split() for l in open(os.path.join(s, "Lazega-Law-Firm_nodes.txt"), encoding="utf-8")][1:]
    rows = [r for r in rows if r]
    for col, name in ((3, "office"), (6, "practice")):      # cot nodeOffice, nodePractice
        with open(os.path.join(a.dst, "Lazega", f"Lazega_labels_{name}.txt"), "w", encoding="utf-8") as f:
            f.write("".join(f"{r[0]} {r[col]}\n" for r in rows))


if __name__ == "__main__":
    main()
