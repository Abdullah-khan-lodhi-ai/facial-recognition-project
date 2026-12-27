import os, glob, random, cv2, numpy as np, torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_lfw_people, get_data_home
from sklearn.metrics import roc_auc_score

img_size = 96
emb_size = 128
margin = 0.45
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", device)

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

lfw_dir = os.path.join(get_data_home(), "lfw_home", "lfw_funneled")
if not os.path.exists(lfw_dir):
    fetch_lfw_people(min_faces_per_person=70, color=False, resize=0.4)

people = {}
counts = []
for name in sorted(os.listdir(lfw_dir)):
    pics = sorted(glob.glob(os.path.join(lfw_dir, name, "*.jpg")))
    if len(pics) > 0:
        people[name] = pics
        counts.append(len(pics))

one_pic = counts.count(1)
print("people:", len(people), "images:", sum(counts), "1-photo people:", one_pic, "size: 250x250")

plt.hist(counts, bins=40)
plt.yscale("log")
plt.title("images per person")
plt.show()

plt.bar(["1 photo", "2+ photos"], [one_pic, len(counts) - one_pic])
plt.title("class imbalance")
plt.show()

yunet = os.path.expanduser("~/.yunet.onnx")
det = cv2.FaceDetectorYN.create(yunet, "", (320, 320), 0.75, 0.3, 5000) if os.path.exists(yunet) else None

def read_face(path):
    im = cv2.imread(path)
    h, w = im.shape[:2]
    if h == 250 and w == 250:
        im = im[55:195, 55:195]
    elif det is not None:
        sc = 640.0 / max(h, w) if max(h, w) > 640 else 1.0
        sm = cv2.resize(im, (int(w * sc), int(h * sc)))
        det.setInputSize((sm.shape[1], sm.shape[0]))
        _, boxes = det.detect(sm)
        if boxes is not None:
            b = boxes[0]
            x, y, bw, bh = int(b[0] / sc), int(b[1] / sc), int(b[2] / sc), int(b[3] / sc)
            pad = int(max(bw, bh) * 0.1)
            im = im[max(0, y - pad):min(h, y + bh + pad), max(0, x - pad):min(w, x + bw + pad)]
    im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    return cv2.resize(im, (img_size, img_size))

def aug_face(im):
    if random.random() < 0.5:
        im = im[:, ::-1].copy()
    if random.random() < 0.5:
        p = random.randint(1, 6)
        x0, y0 = random.randint(0, p), random.randint(0, p)
        im = cv2.resize(im[y0:img_size - (p - y0), x0:img_size - (p - x0)], (img_size, img_size))
    if random.random() < 0.4:
        ang = random.uniform(-8, 8)
        mat = cv2.getRotationMatrix2D((img_size / 2, img_size / 2), ang, 1.0)
        im = cv2.warpAffine(im, mat, (img_size, img_size), borderMode=cv2.BORDER_REFLECT)
    if random.random() < 0.5:
        a = random.uniform(0.85, 1.15)
        b = random.uniform(-12, 12)
        im = np.clip(im.astype(np.float32) * a + b, 0, 255).astype(np.uint8)
    return im

def to_tensor(rgb):
    arr = (rgb.astype(np.float32) / 255.0 - 0.5) / 0.5
    return torch.from_numpy(arr.transpose(2, 0, 1))

multi = [name for name in people if len(people[name]) >= 2]
random.shuffle(multi)
cut1 = int(len(multi) * 0.75)
cut2 = int(len(multi) * 0.85)
train_ppl = multi[:cut1]
val_ppl = multi[cut1:cut2]
test_ppl = multi[cut2:]
print("train:", len(train_ppl), "val:", len(val_ppl), "test:", len(test_ppl))

tr_imgs, tr_ids, va_imgs, va_ids = [], [], [], []
for pid in range(len(train_ppl)):
    for p in people[train_ppl[pid]]:
        tr_imgs.append(read_face(p))
        tr_ids.append(pid)
for p in sorted(glob.glob("../*.jpeg")):
    tr_imgs.append(read_face(p))
    tr_ids.append(len(train_ppl))
for pid in range(len(val_ppl)):
    for p in people[val_ppl[pid]]:
        va_imgs.append(read_face(p))
        va_ids.append(pid)

class FaceTripletDataset(Dataset):
    def __init__(self, imgs, ids, steps, aug=False):
        self.imgs, self.steps, self.aug, self.by_id = imgs, steps, aug, {}
        for i in range(len(ids)):
            self.by_id.setdefault(ids[i], []).append(i)
        self.pids = list(self.by_id.keys())
    def __len__(self):
        return self.steps
    def __getitem__(self, idx):
        pid = self.pids[idx % len(self.pids)]
        a, p = random.sample(self.by_id[pid], 2)
        other = pid
        while other == pid:
            other = random.choice(self.pids)
        n = random.choice(self.by_id[other])
        ia, ip, ineg = self.imgs[a], self.imgs[p], self.imgs[n]
        if self.aug:
            ia, ip, ineg = aug_face(ia), aug_face(ip), aug_face(ineg)
        return to_tensor(ia), to_tensor(ip), to_tensor(ineg), pid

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
    def forward(self, a, p, n):
        return self.get_emb(a), self.get_emb(p), self.get_emb(n)

class TripLoss(nn.Module):
    def __init__(self, m=0.45):
        super().__init__()
        self.m = m
    def forward(self, a, p, n):
        d1 = torch.sqrt(torch.sum((a - p) ** 2, dim=1) + 1e-8)
        d2 = torch.sqrt(torch.sum((a - n) ** 2, dim=1) + 1e-8)
        return torch.clamp(d1 - d2 + self.m, min=0.0).mean()

def pick_neg(av, pv, nv, ids, mode):
    if mode == "easy":
        return nv
    pool = torch.cat([av, pv], dim=0)
    pool_ids = torch.cat([ids, ids], dim=0)
    a_np = av.detach().cpu().numpy()
    p_np = pv.detach().cpu().numpy()
    pool_np = pool.detach().cpu().numpy()
    id_np = ids.cpu().numpy()
    pid_np = pool_ids.cpu().numpy()
    picked = []
    for i in range(len(id_np)):
        pos_d = float(np.linalg.norm(a_np[i] - p_np[i]))
        ds = np.linalg.norm(pool_np - a_np[i], axis=1)
        ds[pid_np == id_np[i]] = 999.0
        if mode == "hard":
            picked.append(int(np.argmin(ds)))
        else:
            band = np.where((ds > pos_d) & (ds < pos_d + margin))[0]
            if len(band) > 0:
                picked.append(int(band[np.argmin(ds[band])]))
            else:
                picked.append(int(np.argmin(ds)))
    return pool[torch.tensor(picked, device=av.device)]

tr_loader = DataLoader(FaceTripletDataset(tr_imgs, tr_ids, 7680, aug=True), batch_size=64, shuffle=True, drop_last=True)
va_loader = DataLoader(FaceTripletDataset(va_imgs, va_ids, 640, aug=False), batch_size=64)

va_by = {}
for i in range(len(va_ids)):
    va_by.setdefault(va_ids[i], []).append(i)
vkeys = [k for k in va_by if len(va_by[k]) >= 2]
vp1, vp2, vlbl = [], [], []
for _ in range(500):
    a, b = random.sample(va_by[random.choice(vkeys)], 2)
    vp1.append(a); vp2.append(b); vlbl.append(1)
    k1, k2 = random.sample(vkeys, 2)
    vp1.append(random.choice(va_by[k1])); vp2.append(random.choice(va_by[k2])); vlbl.append(0)

def eval_val(model, crit):
    model.eval()
    vl, vecs = [], []
    with torch.no_grad():
        for a, p, n, _ in va_loader:
            av, pv, nv = model(a.to(device), p.to(device), n.to(device))
            vl.append(crit(av, pv, nv).item())
        for i in range(0, len(va_imgs), 128):
            b1 = torch.stack([to_tensor(im) for im in va_imgs[i:i + 128]]).to(device)
            b2 = torch.stack([to_tensor(im[:, ::-1].copy()) for im in va_imgs[i:i + 128]]).to(device)
            v = F.normalize(model.get_emb(b1) + model.get_emb(b2), p=2, dim=1)
            vecs.append(v.cpu().numpy())
    vecs = np.concatenate(vecs, axis=0)
    ds = np.linalg.norm(vecs[vp1] - vecs[vp2], axis=1)
    return float(np.mean(vl)), float(roc_auc_score(vlbl, -ds))

def run_training(mode, epochs):
    torch.manual_seed(42)
    model = MyFaceNet(emb_size).to(device)
    crit = TripLoss(margin)
    opt = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0.0005)
    tr_h, va_h, auc_h = [], [], []
    best_auc, best_w = -1.0, None
    for ep in range(1, epochs + 1):
        if ep == 20:
            for g in opt.param_groups: g["lr"] = 0.0003
        if ep == 32:
            for g in opt.param_groups: g["lr"] = 0.0001
        model.train()
        cur = "easy" if (mode == "semi" and ep <= 2) else mode
        ls = []
        for a, p, n, ids in tr_loader:
            av, pv, nv = model(a.to(device), p.to(device), n.to(device))
            loss = crit(av, pv, pick_neg(av, pv, nv, ids.to(device), cur))
            opt.zero_grad(); loss.backward(); opt.step(); ls.append(loss.item())
        vl, va = eval_val(model, crit)
        tr_h.append(float(np.mean(ls))); va_h.append(vl); auc_h.append(va)
        if va > best_auc:
            best_auc = va
            best_w = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        print(mode, "ep", ep, "loss:", round(tr_h[-1], 4), "val:", round(vl, 4), "auc:", round(va, 4))
    return best_w, best_auc, tr_h, va_h, auc_h

res_easy = run_training("easy", 10)
res_hard = run_training("hard", 10)
res_semi = run_training("semi", 40)

torch.save({
    "weights": res_semi[0],
    "sz": img_size,
    "emb": emb_size,
    "margin": margin,
    "thresh": 0.58,
    "lfw_dir": lfw_dir,
    "test": test_ppl
}, "model.pt")
print("saved model.pt | semi best val auc:", round(res_semi[1], 4))

plt.plot(res_easy[2], label="easy")
plt.plot(res_semi[2][:10], label="semi")
plt.plot(res_hard[2], label="hard")
plt.title("mining comparison")
plt.legend()
plt.show()

plt.plot(res_semi[2], label="train")
plt.plot(res_semi[3], label="val")
plt.title("loss curves")
plt.legend()
plt.show()

plt.plot(res_semi[4], label="val auc")
plt.title("validation auc")
plt.legend()
plt.show()
