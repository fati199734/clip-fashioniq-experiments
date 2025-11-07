import argparse, os, pandas as pd
from PIL import Image

def load_paths(csv_path):
    df = pd.read_csv(csv_path)
    for col in ["path","image_path","img","file"]:
        if col in df.columns:
            return df[col].astype(str).tolist()
    for c in df.columns:
        s = df[c].astype(str)
        if s.str.contains(r"[\\/].+\.(jpg|jpeg|png|bmp)", case=False, regex=True).any():
            return s.tolist()
    raise ValueError("Colonne de chemins d’images introuvable dans le CSV.")

def ask_relevance(img_path, rank):
    print(f"\n[RANK {rank}] {img_path}")
    try:
        Image.open(img_path).show()  # ouvre l'image (Windows: Photos)
    except Exception as e:
        print(f"⚠️ Impossible d’ouvrir l'image: {e}")
    while True:
        r = input("Pertinent ? (y/n) : ").strip().lower()
        if r in ("y","n"):
            return 1 if r=="y" else 0
        print("Tape 'y' ou 'n'.")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--k", nargs="+", type=int, default=[5,10])
    ap.add_argument("--max_show", type=int, default=10)
    args = ap.parse_args()

    paths = load_paths(args.csv)[:args.max_show]
    print(f"➡️ Évalue visuellement les {len(paths)} premières images de: {args.csv}")

    relevances = []
    for i, p in enumerate(paths, start=1):
        relevances.append(ask_relevance(p, i))

    for k in args.k:
        k = min(k, len(relevances))
        p_at_k = sum(relevances[:k]) / float(k) if k>0 else 0.0
        print(f"Precision@{k} = {sum(relevances[:k])}/{k} = {p_at_k:.2f}")

if __name__ == "__main__":
    main()
