import sys
import cv2
import face_recognition
import json
import os
from PyQt5.QtWidgets import (
    QApplication, QLabel, QWidget, QVBoxLayout, QPushButton,
    QLineEdit, QFormLayout, QDialog, QDialogButtonBox
)
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtCore import QTimer


DATA_FILE = "face_data.json"


# 📌 Yangi odam qo‘shish oynasi
class RegisterDialog(QDialog):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Yangi odam ma’lumotlari")
        self.layout = QFormLayout()

        self.name_input = QLineEdit()
        self.age_input = QLineEdit()
        self.job_input = QLineEdit()
        self.phone_input = QLineEdit()

        self.layout.addRow("Ism:", self.name_input)
        self.layout.addRow("Yosh:", self.age_input)
        self.layout.addRow("Kasb:", self.job_input)
        self.layout.addRow("Telefon:", self.phone_input)

        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)

        self.layout.addWidget(self.buttons)
        self.setLayout(self.layout)

    def get_data(self):
        return {
            "ism": self.name_input.text(),
            "yosh": self.age_input.text(),
            "kasb": self.job_input.text(),
            "telefon": self.phone_input.text()
        }


# 📌 Face ID oynasi
class FaceID(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Face ID - PyQt + JSON")
        self.setGeometry(100, 100, 800, 600)

        # Layout
        self.layout = QVBoxLayout()
        self.label = QLabel(self)
        self.layout.addWidget(self.label)

        self.btn_start = QPushButton("Kamerani ishga tushur")
        self.btn_stop = QPushButton("To‘xtatish")
        self.btn_register = QPushButton("Yangi odam qo‘shish")
        self.layout.addWidget(self.btn_start)
        self.layout.addWidget(self.btn_stop)
        self.layout.addWidget(self.btn_register)
        self.setLayout(self.layout)

        self.cap = cv2.VideoCapture(0)
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)

        self.btn_start.clicked.connect(self.start_camera)
        self.btn_stop.clicked.connect(self.stop_camera)
        self.btn_register.clicked.connect(self.register_face)

        # Ma’lumotlarni JSON’dan yuklash
        self.known_encodings = []
        self.known_info = []
        self.load_data()

    def start_camera(self):
        self.timer.start(30)

    def stop_camera(self):
        self.timer.stop()

    def register_face(self):
        dialog = RegisterDialog()
        if dialog.exec_() == QDialog.Accepted:
            user_info = dialog.get_data()

            ret, frame = self.cap.read()
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            encodings = face_recognition.face_encodings(rgb_frame)
            if encodings:
                self.known_encodings.append(encodings[0])
                self.known_info.append(user_info)
                print(f"{user_info['ism']} bazaga qo‘shildi!")
                self.save_data()
            else:
                print("Yuz topilmadi!")

    def update_frame(self):
        ret, frame = self.cap.read()
        if ret:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            face_locations = face_recognition.face_locations(rgb_frame)
            face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)

            for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
                text = "Noma’lum"

                matches = face_recognition.compare_faces(self.known_encodings, face_encoding)
                if True in matches:
                    idx = matches.index(True)
                    info = self.known_info[idx]
                    text = f"{info['ism']} ({info['yosh']} yosh) - {info['kasb']}"

                cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
                cv2.putText(frame, text, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            rgb_show = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb_show.shape
            bytes_per_line = ch * w
            qt_image = QImage(rgb_show.data, w, h, bytes_per_line, QImage.Format_RGB888)
            self.label.setPixmap(QPixmap.fromImage(qt_image))

    def save_data(self):
        data = []
        for encoding, info in zip(self.known_encodings, self.known_info):
            data.append({
                "encoding": encoding.tolist(),
                "info": info
            })
        with open(DATA_FILE, "w") as f:
            json.dump(data, f)

    def load_data(self):
        if os.path.exists(DATA_FILE):
            with open(DATA_FILE, "r") as f:
                data = json.load(f)
                for item in data:
                    self.known_encodings.append(item["encoding"])
                    self.known_info.append(item["info"])

            # JSON’dan kelgan ma’lumotlarni numpy arrayga qaytarish
            import numpy as np
            self.known_encodings = [np.array(enc) for enc in self.known_encodings]

    def closeEvent(self, event):
        self.cap.release()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = FaceID()
    window.show()
    sys.exit(app.exec_())
