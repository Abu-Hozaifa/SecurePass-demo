"""Read-only helper: shows what the phone-guard model (EfficientDet-Lite0) sees, live.

Run from the SecurePass folder:  python tools_phone_check.py [--camera 0]
Every object the model finds above score 0.10 is boxed and labelled (all COCO classes, not only
"cell phone"), and the best "cell phone" score so far is shown. The phone guard rejects only
when "cell phone" reaches --phone-threshold (default 0.5). Nothing is saved. Press q to quit.
"""
import argparse
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

from modules.overlay import put_text
from modules.phone_guard import DEFAULT_PHONE_MODEL
from webcam_demo import open_camera

WIN = "phone check (q = quit)"


def put(frame, text, org, color):
    put_text(frame, text, org, color, 0.6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    args = ap.parse_args()
    options = vision.ObjectDetectorOptions(
        base_options=mp_tasks.BaseOptions(model_asset_buffer=Path(DEFAULT_PHONE_MODEL).read_bytes()),
        running_mode=vision.RunningMode.IMAGE, score_threshold=0.10, max_results=10)
    det = vision.ObjectDetector.create_from_options(options)
    cap = open_camera(args.camera)
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, 1280, 960)
    best_phone = 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        phone_now = 0.0
        for d in result.detections:
            c = d.categories[0]
            b = d.bounding_box
            is_phone = c.category_name == "cell phone"
            if is_phone:
                phone_now = max(phone_now, c.score)
            color = (0, 0, 255) if is_phone else (200, 200, 200)
            cv2.rectangle(frame, (b.origin_x, b.origin_y),
                          (b.origin_x + b.width, b.origin_y + b.height), color, 2)
            put(frame, f"{c.category_name} {c.score:.2f}", (b.origin_x, max(b.origin_y - 6, 14)), color)
        best_phone = max(best_phone, phone_now)
        put(frame, f"cell phone now {phone_now:.2f} | best {best_phone:.2f} | guard needs >= 0.50",
            (10, 28), (0, 255, 255))
        cv2.imshow(WIN, frame)
        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
            break
    cap.release()
    cv2.destroyAllWindows()
    print(f"best 'cell phone' score seen: {best_phone:.2f}")


if __name__ == "__main__":
    main()
