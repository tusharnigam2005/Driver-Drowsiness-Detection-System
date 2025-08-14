import os
import warnings

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['GLOG_minloglevel'] = '2'       
os.environ['absl.logging'] = 'ERROR'       
warnings.filterwarnings("ignore") 

print("Starting Driver Drowsiness Detection Model...")


import cv2
import numpy as np
import mediapipe as mp
from tensorflow.keras.models import load_model
import time

# -------------------- Load Model --------------------
model = load_model(
    r"C:\Users\umang\OneDrive\Desktop\Tushar's Projects\Driver Drowsiness Detection Model\eye_status_model.h5"
)
classes = ['closed', 'open'] 

# -------------------- MediaPipe Face Mesh --------------------
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False, 
    max_num_faces=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# -------------------- Webcam Init --------------------
cap = cv2.VideoCapture(0)
closed_frames = 0
threshold = 15 

# Eye landmark indices
LEFT_EYE_INDICES = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_INDICES = [362, 385, 387, 263, 373, 380]

# -------------------- Helper Functions --------------------
def crop_eye_region(frame, landmarks, indices):
    h, w, _ = frame.shape
    eye_points = [(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in indices]
    x_coords = [pt[0] for pt in eye_points]
    y_coords = [pt[1] for pt in eye_points]
    x_min, x_max = min(x_coords), max(x_coords)
    y_min, y_max = min(y_coords), max(y_coords)

    margin = 5
    y_min = max(0, y_min - margin)
    y_max = min(h, y_max + margin)
    x_min = max(0, x_min - margin)
    x_max = min(w, x_max + margin)

    return frame[y_min:y_max, x_min:x_max]

def preprocess_eye(eye_img):
    if eye_img is None or eye_img.size == 0:
        return None
    eye_img = cv2.resize(eye_img, (24, 24))
    eye_img = cv2.cvtColor(eye_img, cv2.COLOR_BGR2GRAY)
    eye_img = eye_img.astype('float32') / 255.0
    eye_img = np.expand_dims(eye_img, axis=-1)  # channel
    eye_img = np.expand_dims(eye_img, axis=0)   # batch
    return eye_img

# -------------------- Main Loop --------------------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    status = "No face"

    if results.multi_face_landmarks:
        landmarks = results.multi_face_landmarks[0].landmark

        left_eye = crop_eye_region(frame, landmarks, LEFT_EYE_INDICES)
        preprocessed_eye = preprocess_eye(left_eye)

        if preprocessed_eye is not None:
            prediction = model.predict(preprocessed_eye, verbose=0)
            pred_class = np.argmax(prediction)
            status = classes[pred_class]

            if status == "closed":
                closed_frames += 1
            else:
                closed_frames = 0

    # -------------------- Draw Status --------------------
    cv2.putText(frame, f"Status: {status}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    if closed_frames >= threshold:
        cv2.putText(frame, "WAKE UP!", (150, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 4)
        try:
            import winsound
            winsound.Beep(1000, 500)
        except:
            pass

    cv2.imshow("Driver Drowsiness Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
