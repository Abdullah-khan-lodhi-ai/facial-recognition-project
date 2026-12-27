import os, json, time, base64, urllib.request, cv2, numpy as np, torch
import torch.nn as nn
import torch.nn.functional as F
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import FileResponse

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

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
saved = torch.load("model.pt", map_location=device)
model = MyFaceNet(saved["emb"]).to(device)
model.load_state_dict(saved["weights"])
model.eval()

yunet = os.path.expanduser("~/.yunet.onnx")
if not os.path.exists(yunet):
    urllib.request.urlretrieve("https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx", yunet)
det = cv2.FaceDetectorYN.create(yunet, "", (320, 320), 0.75, 0.3, 5000)

gallery = json.load(open("gallery.json")) if os.path.exists("gallery.json") else {}
last_faces, last_ms = [], 0.0
app = FastAPI()

def find_faces(img):
    h, w = img.shape[:2]
    scale = 640.0 / max(h, w) if max(h, w) > 640 else 1.0
    small = cv2.resize(img, (int(w * scale), int(h * scale)))
    det.setInputSize((small.shape[1], small.shape[0]))
    _, boxes = det.detect(small)
    found = []
    if boxes is not None:
        for b in boxes:
            x, y, bw, bh = int(b[0] / scale), int(b[1] / scale), int(b[2] / scale), int(b[3] / scale)
            pad = int(max(bw, bh) * 0.1)
            crop = img[max(0, y - pad):min(h, y + bh + pad), max(0, x - pad):min(w, x + bw + pad)]
            if crop.size > 0:
                rgb = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), (saved["sz"], saved["sz"]))
                found.append(([max(0, x), max(0, y), bw, bh], rgb))
    return found

def get_vec(rgb):
    a1 = (rgb.astype(np.float32) / 255.0 - 0.5) / 0.5
    a2 = (rgb[:, ::-1].astype(np.float32) / 255.0 - 0.5) / 0.5
    t = torch.stack([torch.from_numpy(a1.transpose(2, 0, 1)), torch.from_numpy(a2.transpose(2, 0, 1))]).to(device)
    with torch.no_grad():
        v = model.get_emb(t).sum(dim=0)
        return F.normalize(v, p=2, dim=0).cpu().numpy()

def check_faces(img):
    t1 = time.time()
    faces = []
    for box, crop in find_faces(img):
        vec = get_vec(crop)
        best_name, best_dist = "Unknown", 2.0
        for name in gallery:
            avg = np.mean(gallery[name], axis=0)
            avg = avg / (np.linalg.norm(avg) + 1e-8)
            d = float(np.linalg.norm(vec - avg))
            if d < best_dist: best_dist, best_name = d, name
        if best_dist > saved["thresh"]: best_name = "Unknown"
        conf = round(max(0.0, (1.0 - best_dist / 2.0) * 100.0), 1)
        faces.append({"box": box, "name": best_name, "dist": round(best_dist, 3), "conf": conf})
    return faces, (time.time() - t1) * 1000.0

@app.get("/")
def home():
    return FileResponse("ui.html")

@app.post("/image")
async def check_image(file: UploadFile = File(...)):
    open("temp.jpg", "wb").write(await file.read())
    img = cv2.imread("temp.jpg")
    if img is None: return {"error": "Could not read image"}
    faces, ms = check_faces(img)
    return {"faces": faces, "ms": round(ms, 1), "fps": round(1000.0 / max(ms, 0.1), 1)}

@app.post("/webcam")
async def check_webcam(img_data: str = Form(...), skip: int = Form(3), count: int = Form(0)):
    global last_faces, last_ms
    if count == 0 or count % max(1, skip) == 0 or last_ms == 0.0:
        open("cam.jpg", "wb").write(base64.b64decode(img_data.split(",")[1]))
        img = cv2.imread("cam.jpg")
        if img is not None: last_faces, last_ms = check_faces(img)
    return {"faces": last_faces, "ms": round(last_ms, 1), "fps": round(1000.0 / max(last_ms, 0.1), 1), "skip": skip}

@app.post("/video")
async def check_video(file: UploadFile = File(...), skip: int = 3):
    skip = max(1, skip)
    open("temp.mp4", "wb").write(await file.read())
    cap = cv2.VideoCapture("temp.mp4")
    if not cap.isOpened(): return {"error": "Could not open video"}
    vfps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frames, saved_f, i, ran, t1 = [], [], 0, 0, time.time()
    while True:
        ok, frame = cap.read()
        if not ok: break
        if i % skip == 0: saved_f, _ = check_faces(frame); ran += 1
        frames.append(saved_f); i += 1
    cap.release()
    dt = max(time.time() - t1, 0.001)
    return {"vfps": round(vfps, 2), "skip": skip, "total": i, "ran": ran, "fps": round(i / dt, 1), "ms": round(dt * 1000 / max(ran, 1), 1), "frames": frames}

@app.post("/enroll")
async def enroll(name: str = Form(...), file: UploadFile = File(None), img_data: str = Form(None)):
    name = name.strip()
    if name == "": return {"error": "Name cannot be empty"}
    if file is not None:
        open("temp.jpg", "wb").write(await file.read())
        img = cv2.imread("temp.jpg")
    elif img_data is not None:
        open("cam.jpg", "wb").write(base64.b64decode(img_data.split(",")[1]))
        img = cv2.imread("cam.jpg")
    else: return {"error": "No image given"}
    found = find_faces(img) if img is not None else []
    if len(found) == 0: return {"error": "No face found in photo"}
    gallery.setdefault(name, []).append(get_vec(found[0][1]).tolist())
    json.dump(gallery, open("gallery.json", "w"))
    return {"name": name, "count": len(gallery[name])}

@app.get("/gallery")
def get_gallery():
    return {"thresh": saved["thresh"], "people": [{"name": k, "count": len(gallery[k])} for k in sorted(gallery)]}

@app.delete("/gallery/{name}")
def remove_person(name: str):
    if name in gallery: del gallery[name]; json.dump(gallery, open("gallery.json", "w"))
    return {"ok": True}
