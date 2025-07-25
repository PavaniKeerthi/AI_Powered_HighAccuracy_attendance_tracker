# face_detector.py
import cv2
import numpy as np
from typing import List, Dict

class FaceDetector:
    def __init__(self):
        """Initialize a simple face detector for visualization."""
        try:
            cascade_path = cv2.data.haarcascades
            self.face_cascade = cv2.CascadeClassifier(cascade_path + 'haarcascade_frontalface_default.xml')
        except Exception as e:
            raise RuntimeError(f"Could not load Haar cascades: {e}")

    def draw_face_boxes(self, image: np.ndarray) -> None:
        """
        Detects faces and draws a neutral blue rectangle around them for visualization.
        This method modifies the image in place and does not return anything.
        """
        gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        faces = self.face_cascade.detectMultiScale(
            gray_image,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(40, 40)
        )
        
        for (x, y, w, h) in faces:
            # Draw a neutral blue box. The AI determines the actual status.
            cv2.rectangle(image, (x, y), (x+w, y+h), (255, 0, 0), 2)