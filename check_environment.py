"""Reports Python, OpenCV, ONNX Runtime providers (GPU check) and camera access."""
import sys

import cv2

print("Python :", sys.version.split()[0])
print("OpenCV :", cv2.__version__)
try:
    import onnxruntime as ort
    print("ONNX Runtime:", ort.__version__, "providers:", ort.get_available_providers())
except ImportError:
    print("ONNX Runtime: not installed yet (needed from Milestone 3)")

for i in range(3):
    cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
    ok = cap.isOpened() and cap.read()[0]
    print(f"Camera {i}:", "OK" if ok else "not available")
    cap.release()
