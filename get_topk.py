import argparse, numpy as np, torch, clip
from PIL import Image

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="fiq_clip_b32_index.npz")
    ap.add_argument("--query_text", default="")
    ap.add_argument("--ref_image", default="", help="optional path to a reference image to compose with text")
    ap.add_argument("--alpha", type=float, default=1.0, help="weight for text when composing: q = img + alpha*text")
    ap.add_argument("--topk", type=int, default=10)
    args = ap.parse_args()

    data = np.load(args.index, allow_pickle=True)
    feats = torch.tensor(data["feats"]).float()          # (N,512) normalized
    paths = data["paths"].astype(str).tolist()

    device = "cpu"
    model, preprocess = clip.load("ViT-B/32", device=device, jit=False)
    model.eval()

    with torch.no_grad():
        q = None

        # optional composed query: reference image + text
        if args.ref_image:
            im = Image.open(args.ref_image).convert("RGB")
            im_t = preprocess(im).unsqueeze(0).to(device)
            q_img = model.encode_image(im_t)
            q_img = q_img / q_img.norm(dim=-1, keepdim=True)

            if args.query_text.strip():
                text = clip.tokenize([args.query_text]).to(device)
                q_txt = model.encode_text(text)
                q_txt = q_txt / q_txt.norm(dim=-1, keepdim=True)
                q = (q_img + args.alpha * q_txt).cpu()
            else:
                q = q_img.cpu()

        else:
            # text-only query
            assert args.query_text.strip(), "Provide --query_text or --ref_image"
            text = clip.tokenize([args.query_text]).to(device)
            q = model.encode_text(text)
            q = q / q.norm(dim=-1, keepdim=True)
            q = q.cpu()

        # cosine sim since feats are normalized
        sims = (q @ feats.T).squeeze(0)   # (N,)
        topk = torch.topk(sims, k=min(args.topk, feats.shape[0]))
        idxs = topk.indices.tolist()
        scores = topk.values.tolist()

        print("\nTop results:")
        for rank, (i, s) in enumerate(zip(idxs, scores), 1):
            print(f"{rank:2d}. {paths[i]}   score={s:.4f}")

if __name__ == "__main__":
    main()
