import argparse, csv, numpy as np, torch, clip
from PIL import Image

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--out_csv", default="results.csv")
    ap.add_argument("--query_text", default="")
    ap.add_argument("--ref_image", default="")
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--topk", type=int, default=10)
    args = ap.parse_args()

    data = np.load(args.index, allow_pickle=True)
    feats = torch.tensor(data["feats"]).float()
    paths = data["paths"].astype(str).tolist()

    device = "cpu"
    model, preprocess = clip.load("ViT-B/32", device=device, jit=False)
    model.eval()

    with torch.no_grad():
        if args.ref_image:
            im = Image.open(args.ref_image).convert("RGB")
            im_t = preprocess(im).unsqueeze(0).to(device)
            q_img = model.encode_image(im_t); q_img = q_img / q_img.norm(dim=-1, keepdim=True)
            if args.query_text.strip():
                txt = clip.tokenize([args.query_text]).to(device)
                q_txt = model.encode_text(txt); q_txt = q_txt / q_txt.norm(dim=-1, keepdim=True)
                q = (q_img + args.alpha * q_txt).cpu()
            else:
                q = q_img.cpu()
        else:
            assert args.query_text.strip(), "Provide --query_text or --ref_image"
            txt = clip.tokenize([args.query_text]).to(device)
            q = model.encode_text(txt); q = q / q.norm(dim=-1, keepdim=True); q = q.cpu()

        sims = (q @ feats.T).squeeze(0)
        k = min(args.topk, feats.shape[0])
        vals, idxs = torch.topk(sims, k=k)
        rows = [("rank","score","path")]
        for r,(v,i) in enumerate(zip(vals.tolist(), idxs.tolist()),1):
            rows.append((r, f"{v:.4f}", paths[i]))

    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerows(rows)

    print(f"✅ Saved CSV: {args.out_csv}")

if __name__ == "__main__":
    main()
