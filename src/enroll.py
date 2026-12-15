import cv2                          # OpenCV: read video, show frames
import numpy as np                  # NumPy: math on fingerprints
from insightface.app import FaceAnalysis  # the face brain

# ---------- 1. LOAD THE BRAIN ----------
app = FaceAnalysis(name="buffalo_l")        # load face detection + recognition model
app.prepare(ctx_id=-1, det_size=(640, 640)) # run on CPU, look for faces in 640x640 image

# ---------- 2. OPEN THE VIDEO FILE ----------
cap = cv2.VideoCapture(r"C:\Users\s.eskandari.MEHRCOMTECH\Downloads\IMG_2013.mp4")      # open the mp4 file instead of webcam
embeddings = []                             # empty list to store fingerprints
NAME = input("Type your name: ")            # ask user for name (used as key later)

# ---------- 3. LOOP THROUGH VIDEO FRAMES ----------
while True:                                 # keep reading frames until video ends
    ok, frame = cap.read()                  # read one frame; ok=False if video ended
    if not ok:                              # if video finished or failed
        break                               # stop the loop

    faces = app.get(frame)                  # find all faces in this frame

    for f in faces:                         # loop over each face found
        x1, y1, x2, y2 = f.bbox.astype(int) # get face box corners as integers
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2) # draw green box

    # show how many fingerprints captured so far
    cv2.putText(frame, f"Captured: {len(embeddings)}/3", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.imshow("Enroll from video", frame)  # show frame in a window

    key = cv2.waitKey(1) & 0xFF             # wait 1ms for key press; clean result

    # press SPACE to capture, only if exactly 1 face is visible
    if key == 32 and len(faces) == 1:       # 32 = SPACE key
        embeddings.append(faces[0].embedding)  # save the 512-number fingerprint
        print(f"  Captured {len(embeddings)}/3") # print progress
        if len(embeddings) == 3:            # if we have 3 captures
            break                           # stop capturing

    if key == 27:                           # 27 = ESC key
        break                               # quit early

# ---------- 4. CLEANUP ----------
cap.release()                               # close the video file
cv2.destroyAllWindows()                     # close all OpenCV windows

# ---------- 5. VALIDATE ----------
if len(embeddings) < 3:                     # if fewer than 3 captures
    print("Not enough captures. Try again.") # tell user
    exit()                                  # stop the program

# ---------- 6. AVERAGE + NORMALIZE ----------
mean_emb = np.mean(embeddings, axis=0)      # average the 3 fingerprints -> 1 fingerprint
mean_emb = mean_emb / np.linalg.norm(mean_emb) # make its length exactly 1 (normalize)

# ---------- 7. SAVE TO FILE ----------
np.savez("whitelist.npz", **{NAME: mean_emb}) # save name -> fingerprint in a .npz file
print(f"Saved '{NAME}' to whitelist.npz ✅")   # confirm success