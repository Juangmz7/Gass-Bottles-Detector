from PyQt6.QtWidgets import (
    QApplication, QWidget, QLabel, QPushButton,
    QHBoxLayout, QVBoxLayout
)
import cv2
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtCore import QTimer, Qt
import time

from PyQt6.QtWidgets import QWidget, QLabel, QVBoxLayout
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtCore import QThread, pyqtSignal, Qt
import cv2
from scripts.helpers import process_frame

class VideoThread(QThread):
    frame_ready = pyqtSignal(object, str)  # processed frame and result text

    def __init__(self, video_path, video_index, controller):
        super().__init__()
        self.cap = cv2.VideoCapture(video_path)
        self.video_index = video_index
        self.controller = controller
        self.running = True
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30
        self.frame_interval = 1.0 / self.fps

    def run(self):
        import time
        last_time = time.time()
        while self.running:
            if self.controller.paused:
                time.sleep(0.01)
                continue

            now = time.time()
            elapsed = now - last_time
            if elapsed < self.frame_interval:
                time.sleep(self.frame_interval - elapsed)
                continue
            last_time = now

            ret, frame = self.cap.read()
            if not ret:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue

            processed_frame, result_text = process_frame(frame, self.video_index)
            self.frame_ready.emit(processed_frame, result_text)

    def stop(self):
        self.running = False
        self.quit()
        self.wait()
        self.cap.release()



class VideoController:
    def __init__(self):
        self.paused = False

    def toggle_pause(self):
        self.paused = not self.paused



class VideoWidget(QWidget):
    def __init__(self, video_path, controller, video_index):
        super().__init__()

        self.controller = controller
        self.video_index = video_index

        # Video display
        self.label = QLabel()
        self.label.setFixedSize(400, 300)
        self.label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.label.setStyleSheet("background: black;")

        # Results box
        self.result_box = QLabel("No results yet")
        self.result_box.setStyleSheet("""
            background-color: #1e1e1e;
            color: white;
            border: 1px solid #444;
            border-radius: 4px;
            padding: 6px;
        """)
        self.result_box.setWordWrap(True)
        self.result_box.setMinimumHeight(50)

        layout = QVBoxLayout()
        layout.addWidget(self.label)
        layout.addWidget(self.result_box)
        self.setLayout(layout)

        # Start video thread
        self.thread = VideoThread(video_path, video_index, controller)
        self.thread.frame_ready.connect(self.update_frame)
        self.thread.start()

    def update_frame(self, frame, result_text):
        # Display frame
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = frame_rgb.shape
        qimg = QImage(frame_rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)
        pix = QPixmap.fromImage(qimg).scaled(
            self.label.width(),
            self.label.height(),
            Qt.AspectRatioMode.KeepAspectRatio
        )
        self.label.setPixmap(pix)

        # Update results
        if result_text is not None:
            self.result_box.setText(result_text)

    def closeEvent(self, event):
        self.thread.stop()
        super().closeEvent(event)



class MultiVideoPlayer(QWidget):
    def __init__(self, v1, v2, v3):
        super().__init__()
        self.setWindowTitle("PyQt6 Multi-Video Player")

        self.controller = VideoController()

        # Play/pause only
        self.global_pause = QPushButton("Play / Pause All")
        self.global_pause.clicked.connect(self.controller.toggle_pause)

        control_row = QHBoxLayout()
        control_row.addWidget(self.global_pause)

        # Create videos
        self.vw1 = VideoWidget(v1, self.controller, 0)
        self.vw2 = VideoWidget(v2, self.controller, 1)
        self.vw3 = VideoWidget(v3, self.controller, 2)

        video_row = QHBoxLayout()
        video_row.addWidget(self.vw1)
        video_row.addWidget(self.vw2)
        video_row.addWidget(self.vw3)

        main_layout = QVBoxLayout()
        main_layout.addLayout(control_row)
        main_layout.addLayout(video_row)
        self.setLayout(main_layout)
