import os, sys, argparse, glob
import numpy as np
import torch
import clip
from PIL import Image
from tqdm import tqdm

def load_image_paths(root, max_images):
    exts = {".jpg", ".jpeg", ".png"}
    imgs = [p for p in glob.glob(os.path.join(root, "*")) if os.path.splitext(p)[1].lower() in exts]
    # tente aussi les sous-dossiers éventuels
    for sub in ("dress","shirt","toptee"):
        subdir = os.path.join(root, sub)
        if os.path.isdir(subdir):
            imgs += [p for p in glob.glob(os.path.join(subdir, "*")) if os.path.splitext(p)[1].lower() in exts]
    imgs = sorted(set(imgs))
    if max_images and len(imgs) > max_images:
        imgs = imgs[:max_images]
    return imgs

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images_root", required=True, help=r"ex: C:\pic2word_data\FashionIQ\images")
    ap.add_argument("--out", default="fiq_clip_b32_index.npz")
    ap.add_argument("--model", default="ViT-B/32")
    ap.add_argument("--max_images", type=int, default=5000)   # cap pour aller vite en CPU
    ap.add_argument("--batch", type=int, default=64)
    args = ap.parse_args()

    device = "cpu"
    print(f"Loading CLIP {args.model} on CPU…")
    model, preprocess = clip.load(args.model, device=device, jit=False)
    model.eval()

    img_paths = load_image_paths(args.images_root, args.max_images)
    if not img_paths:
        print("No images found in", args.images_root)
        sys.exit(1)
    print(f"Found {len(img_paths)} images.")

    feats, keep_paths = [], []
    with torch.no_grad():
        for i in tqdm(range(0, len(img_paths), args.batch), ncols=80):
            paths = img_paths[i:i+args.batch]
            ims = []
            for p in paths:
                try:
                    ims.append(preprocess(Image.open(p).convert("RGB")))
                except Exception:
                    pass
            if not ims:
                continue
            batch = torch.stack(ims, 0).to(device)
            f = model.encode_image(batch)
            f = f / f.norm(dim=-1, keepdim=True)
            feats.append(f.cpu().numpy())
            keep_paths += paths

    if not feats:
        print("No features computed.")
        sys.exit(1)

    feats = np.concatenate(feats, 0)
    keep_paths = np.array(keep_paths, dtype=object)
    print("Features shape:", feats.shape)
    np.savez_compressed(args.out, feats=feats, paths=keep_paths)
    print("✅ Saved index to", args.out)

if __name__ == "__main__":
    main()
