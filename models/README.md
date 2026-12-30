# Model weights

Weights are not committed to Git (`*.onnx` is ignored).

| Purpose | File | Source | License |
|---|---|---|---|
| Face detection (Milestone 1) | `face_detection_yunet_2023mar.onnx` | OpenCV Zoo, `models/face_detection_yunet` — https://github.com/opencv/opencv_zoo | MIT |

| Face recognition (Milestone 2) | `face_recognition_sface_2021dec.onnx` | OpenCV Zoo, `models/face_recognition_sface` | Apache-2.0 |

| Anti-spoofing (Milestone 3) | `minifasnet_v2.onnx` | Hugging Face `garciafido/minifasnet-v2-anti-spoofing-onnx` (ONNX export of Minivision Silent-Face-Anti-Spoofing MiniFASNetV2, scale 2.7, 80x80) | Apache-2.0 |

| Phone detection (phone guard) | `efficientdet_lite0.tflite` | MediaPipe model storage, EfficientDet-Lite0 float32 (COCO, "cell phone" class) | Apache-2.0 |

Download the anti-spoofing model:

```powershell
Invoke-WebRequest -Uri https://huggingface.co/garciafido/minifasnet-v2-anti-spoofing-onnx/resolve/main/minifasnet_v2.onnx -OutFile models\minifasnet_v2.onnx
```

Download (PowerShell, from the `SecurePass` folder):

```powershell
Invoke-WebRequest -Uri https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx -OutFile models\face_detection_yunet_2023mar.onnx
```

Download the phone detection model:

```powershell
Invoke-WebRequest -Uri https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/float32/latest/efficientdet_lite0.tflite -OutFile models\efficientdet_lite0.tflite
```
