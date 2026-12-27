import os, glob, random, cv2, numpy as np, torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.metrics import roc_curve, auc

random.seed(7)
np.random.seed(7)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class MyFaceNet(nn.Module):
    def __init__(self, emb=128):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(),
            nn.Conv2d(256, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(256, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Dropout(0.3), nn.Linear(512 * 9, emb), nn.BatchNorm1d(emb)
        )
    def get_emb(self, x):
        return F.normalize(self.layers(x), p=2, dim=1)

saved = torch.load("model.pt", map_location=device)
sz = saved["sz"]
model = MyFaceNet(saved["emb"]).to(device)
model.load_state_dict(saved["weights"])
model.eval()

def get_vec(rgb):
    a1 = (rgb.astype(np.float32) / 255.0 - 0.5) / 0.5
    a2 = (rgb[:, ::-1].astype(np.float32) / 255.0 - 0.5) / 0.5
    t = torch.stack([torch.from_numpy(a1.transpose(2, 0, 1)), torch.from_numpy(a2.transpose(2, 0, 1))]).to(device)
    with torch.no_grad():
        v = model.get_emb(t).sum(dim=0)
        return F.normalize(v, p=2, dim=0).cpu().numpy()

imgs, names, vecs = [], [], []
for person in saved["test"]:
    for p in sorted(glob.glob(os.path.join(saved["lfw_dir"], person, "*.jpg"))):
        im = cv2.imread(p)[55:195, 55:195]
        rgb = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2RGB), (sz, sz))
        imgs.append(rgb); names.append(person); vecs.append(get_vec(rgb))
vecs = np.array(vecs)

by_p = {}
for i in range(len(names)):
    by_p.setdefault(names[i], []).append(i)
ppl = [k for k in by_p if len(by_p[k]) >= 2]

i1, i2, y, ds = [], [], [], []
for _ in range(1500):
    a, b = random.sample(by_p[random.choice(ppl)], 2)
    i1.append(a); i2.append(b); y.append(1); ds.append(np.linalg.norm(vecs[a] - vecs[b]))
    k1, k2 = random.sample(ppl, 2)
    a, b = random.choice(by_p[k1]), random.choice(by_p[k2])
    i1.append(a); i2.append(b); y.append(0); ds.append(np.linalg.norm(vecs[a] - vecs[b]))

y, ds = np.array(y), np.array(ds)
fpr, tpr, ths = roc_curve(y, -ds)
roc_auc = float(auc(fpr, tpr))
ver_th = float(-ths[int(np.argmax(tpr - fpr))])
ver_acc = float(np.mean((ds <= ver_th) == y))
print("unseen imgs:", len(imgs), "people:", len(ppl))
print("verification acc:", round(ver_acc * 100, 2), "% | auc:", round(roc_auc, 4), "| thresh:", round(ver_th, 4))

gal_ppl = [k for k in by_p if len(by_p[k]) >= 4][:20]
cents, known_q, unk_q = {}, [], []
for p in gal_ppl:
    ids = by_p[p]; cut = len(ids) // 2
    c = vecs[ids[:cut]].mean(axis=0)
    cents[p] = c / (np.linalg.norm(c) + 1e-8)
    for qi in ids[cut:]: known_q.append((qi, p))
for p in by_p:
    if p not in gal_ppl:
        for qi in by_p[p]:
            if len(unk_q) < len(known_q): unk_q.append(qi)

def predict_name(v):
    best_nm, best_d = "Unknown", 99.0
    for nm in cents:
        d = float(np.linalg.norm(v - cents[nm]))
        if d < best_d: best_d, best_nm = d, nm
    return best_nm, best_d

id_th, best_open = 0.65, -1.0
for cand in np.linspace(0.55, ver_th, 25):
    ok1 = sum(1 for qi, gt in known_q if ((predict_name(vecs[qi])[0] if predict_name(vecs[qi])[1] <= cand else "Unknown") == gt))
    ok2 = sum(1 for qi in unk_q if predict_name(vecs[qi])[1] > cand)
    sc = (ok1 + ok2) / (len(known_q) + len(unk_q))
    if sc > best_open: best_open, id_th = sc, round(float(cand), 3)

c_ok = sum(1 for qi, gt in known_q if predict_name(vecs[qi])[0] == gt)
u_ok = sum(1 for qi in unk_q if predict_name(vecs[qi])[1] > id_th)
print("gallery (th=" + str(id_th) + ") -> closed:", round(c_ok / len(known_q) * 100, 2), "% | open:", round(best_open * 100, 2), "% | unknown rej:", round(u_ok / len(unk_q) * 100, 2), "%")

saved["thresh"] = id_th
saved["ver_thresh"] = round(ver_th, 4)
torch.save(saved, "model.pt")

plt.plot(fpr, tpr)
plt.title("ROC AUC = " + str(round(roc_auc, 3)))
plt.show()

plt.hist(ds[y == 1], bins=30, alpha=0.5, label="same")
plt.hist(ds[y == 0], bins=30, alpha=0.5, label="diff")
plt.axvline(ver_th)
plt.legend()
plt.title("distances")
plt.show()

sel, lbls = [], []
for ci, k in enumerate(gal_ppl[:10]):
    for idx in by_p[k][:20]: sel.append(idx); lbls.append(ci)
pts = TSNE(n_components=2, perplexity=15, random_state=7).fit_transform(vecs[sel])
plt.scatter(pts[:, 0], pts[:, 1], c=lbls)
plt.title("tsne")
plt.show()

pr = (ds <= ver_th).astype(int)
picks = []
for wy, wp, lb in [(1, 1, "OK Same"), (0, 0, "OK Diff"), (0, 1, "Wrong FA"), (1, 0, "Wrong FR")]:
    added = 0
    for k in range(len(y)):
        if y[k] == wy and pr[k] == wp and added < 2: picks.append((k, lb)); added += 1
for idx in range(len(picks)):
    k, lb = picks[idx]
    plt.subplot(2, 4, idx + 1)
    plt.imshow(np.concatenate([imgs[i1[k]], imgs[i2[k]]], axis=1))
    plt.title(lb)
    plt.axis("off")
plt.show()
