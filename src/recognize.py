import cv2
import numpy as np
from insightface.app import FaceAnalysis

THRESHOLD = 0.45     # below this → UNKNOWN

# 1. Load brain
app = FaceAnalysis(name="buffalo_l",providers=["DmlExecutionProvider"])
app.prepare(ctx_id=0, det_size=(640, 640))

# 2. Load whitelist (name → fingerprint)
data = np.load("whitelist.npz")
whitelist = {k: data[k] for k in data.files}
print("Whitelist loaded:", list(whitelist.keys()))

def similarity(a, b):
    # both are normalized, so dot product = cosine similarity
    return float(np.dot(a, b))

cap = cv2.VideoCapture(r"C:\Users\s.eskandari.MEHRCOMTECH\Downloads\IMG_2014.mp4")

while True:
    ok, frame = cap.read()
    if not ok:
        break

    faces = app.get(frame)

    for f in faces:
        emb = f.embedding
        emb = emb / np.linalg.norm(emb)   # normalize to match whitelist

        # find the best match
        best_name, best_score = "UNKNOWN", 0.0
        for name, ref in whitelist.items():
            s = similarity(emb, ref)
            if s > best_score:
                best_name, best_score = name, s

        # decide
        if best_score < THRESHOLD:
            best_name = "UNKNOWN"
            color = (0, 0, 255)      # red = stranger
        else:
            color = (0, 255, 0)      # green = known

        # draw box + label
        x1, y1, x2, y2 = f.bbox.astype(int)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, f"{best_name} {best_score:.2f}",
                    (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    cv2.imshow("Recognize - ESC to quit", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()