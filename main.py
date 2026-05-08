
import sys
import cv2
import numpy as np
import mediapipe as mp

from PyQt5.QtWidgets import QApplication, QLabel, QWidget, QVBoxLayout
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtCore import QTimer


# =========================
# CONFIG
# =========================

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

EAR_THRESHOLD = 0.2
MOVEMENT_THRESHOLD = 25.0
SMOOTHING = 0.3


# =========================
# MAIN APP
# =========================

class EyeTrackingApp(QWidget):

    def __init__(self):
        super().__init__()

        self.setWindowTitle("Eye Tracking System - Thesis Version")
        self.setGeometry(100, 100, 900, 600)

        self.label = QLabel()
        layout = QVBoxLayout()
        layout.addWidget(self.label)
        self.setLayout(layout)

        # Camera
        self.cap = cv2.VideoCapture(0)

        # MediaPipe
        self.mp_face = mp.solutions.face_mesh
        self.face_mesh = self.mp_face.FaceMesh(
            refine_landmarks=True,
            max_num_faces=1
        )

        # State
        self.left_smooth = None
        self.right_smooth = None
        self.prev_center = None

        # FPS tracking
        self.prev_time = cv2.getTickCount()
        self.fps = 0

        # Timer
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)
        self.timer.start(30)

    # =========================
    # UTIL
    # =========================

    def euclidean(self, p1, p2):
        return np.linalg.norm(np.array(p1) - np.array(p2))

    def eye_aspect_ratio(self, eye):
        v1 = self.euclidean(eye[1], eye[5])
        v2 = self.euclidean(eye[2], eye[4])
        h = self.euclidean(eye[0], eye[3])
        return (v1 + v2) / (2.0 * h)

    # =========================
    # FRAME LOOP
    # =========================

    def update_frame(self):

        ret, frame = self.cap.read()
        if not ret:
            return

        # =========================
        # FPS CALCULATION
        # =========================

        current_time = cv2.getTickCount()
        time_diff = (current_time - self.prev_time) / cv2.getTickFrequency()

        if time_diff > 0:
            self.fps = 1.0 / time_diff

        self.prev_time = current_time

        # =========================
        # PROCESS FRAME
        # =========================

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self.face_mesh.process(rgb)

        status = "NO FACE"

        if result.multi_face_landmarks:

            lm = result.multi_face_landmarks[0]

            def get(i):
                p = lm.landmark[i]
                return np.array([int(p.x * w), int(p.y * h)])

            left_eye = np.array([get(i) for i in LEFT_EYE])
            right_eye = np.array([get(i) for i in RIGHT_EYE])

            left_center = np.mean(left_eye, axis=0)
            right_center = np.mean(right_eye, axis=0)

            # smoothing
            if self.left_smooth is None:
                self.left_smooth = left_center
                self.right_smooth = right_center
            else:
                self.left_smooth = SMOOTHING * left_center + (1 - SMOOTHING) * self.left_smooth
                self.right_smooth = SMOOTHING * right_center + (1 - SMOOTHING) * self.right_smooth

            # EAR
            left_ear = self.eye_aspect_ratio(left_eye)
            right_ear = self.eye_aspect_ratio(right_eye)
            avg_ear = (left_ear + right_ear) / 2

            current_center = (self.left_smooth + self.right_smooth) / 2

            # =========================
            # CLASSIFICATION
            # =========================

            if avg_ear < EAR_THRESHOLD:
                status = "BLINK"
                self.prev_center = None

            else:

                if self.prev_center is None:
                    self.prev_center = current_center
                    status = "FIXATION"

                else:
                    movement = np.linalg.norm(current_center - self.prev_center)

                    if movement > MOVEMENT_THRESHOLD:
                        status = "SACCADE"
                    else:
                        status = "FIXATION"

                    self.prev_center = current_center

            # =========================
            # VISUALIZATION
            # =========================

            cv2.circle(frame, tuple(self.left_smooth.astype(int)), 4, (0, 255, 255), -1)
            cv2.circle(frame, tuple(self.right_smooth.astype(int)), 4, (255, 0, 255), -1)
            cv2.circle(frame, tuple(current_center.astype(int)), 5, (0, 255, 0), -1)

        # =========================
        # OVERLAY TEXT
        # =========================

        cv2.putText(frame, f"State: {status}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.putText(frame, f"FPS: {self.fps:.1f}", (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

        # =========================
        # SHOW IN PyQt
        # =========================

        rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        bytes_per_line = ch * w

        qt_img = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
        self.label.setPixmap(QPixmap.fromImage(qt_img))

    # =========================
    # CLEANUP
    # =========================

    def closeEvent(self, event):
        self.cap.release()
        self.face_mesh.close()
        event.accept()


# =========================
# RUN APP
# =========================

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = EyeTrackingApp()
    window.show()
    sys.exit(app.exec_())