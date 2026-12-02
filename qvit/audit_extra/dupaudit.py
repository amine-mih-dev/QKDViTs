"""Near-duplicate / leakage audit across dataset partitions.
Dihedral-invariant perceptual hashing: for every image the 64-bit pHash of the 8 rotations/flips is computed;
the distance between two images is the minimum Hamming distance over the 8 variants of one image vs the
canonical hash of the other. Also exact (byte-level) duplicate detection via MD5.
Usage: python dupaudit.py <root> <out.json> [--max-side 512]
<root>/<split>/<class>/<image>
"""
import sys, os, json, hashlib, itertools, collections
import numpy as np, cv2

def load(p, max_side):
    img = cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None: return None
    h, w = img.shape[:2]; s = max_side / max(h, w)
    if s < 1: img = cv2.resize(img, (int(w*s), int(h*s)), interpolation=cv2.INTER_AREA)
    return img

def dihedral(img):
    out = []
    for k in range(4):
        r = np.rot90(img, k); out += [r, r[:, ::-1]]
    return out

def phash_bits(img):
    g = cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_BGR2GRAY).astype(np.float32)
    g = cv2.resize(g, (32, 32), interpolation=cv2.INTER_AREA)
    d = cv2.dct(g)[:8, :8].ravel()
    return (d > np.median(d[1:])).astype(np.uint8)  # classic 64-bit DCT pHash

def main(root, outp, max_side=512):
    recs = []
    for split in sorted(os.listdir(root)):
        sp = os.path.join(root, split)
        if not os.path.isdir(sp): continue
        for cls in sorted(os.listdir(sp)):
            cp = os.path.join(sp, cls)
            if not os.path.isdir(cp): continue
            for f in sorted(os.listdir(cp)):
                p = os.path.join(cp, f)
                md5 = hashlib.md5(open(p, 'rb').read()).hexdigest()
                img = load(p, max_side)
                if img is None:
                    recs.append(dict(split=split, cls=cls, file=f, bad=True)); continue
                hs = np.stack([phash_bits(v) for v in dihedral(img)])
                recs.append(dict(split=split, cls=cls, file=f, md5=md5, h=hs))
    good = [r for r in recs if not r.get('bad')]
    H0 = np.stack([r['h'][0] for r in good])                 # canonical hashes (N,64)
    HA = np.stack([r['h'] for r in good])                    # (N,8,64)
    N = len(good)
    # min Hamming distance over dihedral variants: D[i,j] = min_k ham(HA[i,k], H0[j])
    D = np.full((N, N), 64, dtype=np.int16)
    for k in range(8):
        d = (HA[:, k, None, :] != H0[None, :, :]).sum(-1)
        D = np.minimum(D, d)
    D = np.minimum(D, D.T); np.fill_diagonal(D, 99)
    splits = [r['split'] for r in good]
    md5c = collections.Counter(r['md5'] for r in good)
    res = dict(root=root, n_files=len(recs), n_bad=len(recs)-N,
               counts={s: collections.Counter(r['cls'] for r in good if r['split'] == s) for s in sorted(set(splits))},
               exact_dup_groups=sum(1 for v in md5c.values() if v > 1))
    pairs = []
    for thr in (0, 4, 8, 10, 12):
        within = 0; cross = collections.Counter(); cross_imgs = collections.Counter()
        I, J = np.where(np.triu(D <= thr, 1))
        for i, j in zip(I, J):
            if splits[i] == splits[j]: within += 1
            else:
                cross['-'.join(sorted((splits[i], splits[j])))] += 1
        # test/val images having at least one near-duplicate in train
        for s in set(splits) - {'train', 'Train'}:
            idx = [i for i in range(N) if splits[i] == s]
            tr = [i for i in range(N) if splits[i].lower() == 'train']
            if tr and idx:
                cross_imgs[s] = int((D[np.ix_(idx, tr)].min(1) <= thr).sum())
        res[f'thr{thr}'] = dict(pairs_within_split=int(within), pairs_cross_split=dict(cross),
                                eval_images_with_train_neighbour=dict(cross_imgs))
    # nearest cross-split examples for inspection
    I, J = np.where(np.triu(D <= 10, 1))
    for i, j in zip(I, J):
        if splits[i] != splits[j]:
            pairs.append((int(D[i, j]), f"{good[i]['split']}/{good[i]['cls']}/{good[i]['file']}",
                          f"{good[j]['split']}/{good[j]['cls']}/{good[j]['file']}"))
    res['cross_pairs_d_le_10'] = sorted(pairs)[:200]
    # nearest-neighbour distance distribution of each eval image to train
    tr = [i for i in range(N) if splits[i].lower() == 'train']
    for s in sorted(set(splits)):
        if s.lower() == 'train': continue
        idx = [i for i in range(N) if splits[i] == s]
        nn = D[np.ix_(idx, tr)].min(1)
        res[f'nn_dist_{s}_to_train'] = dict(zip(*[x.tolist() for x in np.unique(nn, return_counts=True)]))
    json.dump(res, open(outp, 'w'), indent=1, default=lambda o: dict(o) if isinstance(o, collections.Counter) else str(o))
    print(json.dumps({k: v for k, v in res.items() if k != 'cross_pairs_d_le_10'}, indent=1, default=str))
    print('closest cross-split pairs:', res['cross_pairs_d_le_10'][:15])

if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 512)
