"""Camera captions must stay completely inside the frame."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from modules.anti_spoofing import SPOOF_REASON  # noqa: E402
from modules.overlay import put_text  # noqa: E402
from modules.phone_guard import PHONE_WARNING  # noqa: E402

W, H = 640, 480
LONG = [f"REJECTED: {SPOOF_REASON}", PHONE_WARNING,
        "Mohammad Abdul Rahman Siddiqui: already marked in this session", "X" * 90]


class PutTextTest(unittest.TestCase):
    def check(self, text, org, scale):
        # Draw on an oversized canvas and use the frame as a window into it: any ink
        # outside the window is text the user would not have seen.
        pad = 2000
        canvas = np.zeros((H + 2 * pad, W + 2 * pad, 3), np.uint8)
        frame = canvas[pad:pad + H, pad:pad + W]
        put_text(frame, text, org, (255, 255, 255), scale, outline_color=(1, 1, 1))
        total = np.count_nonzero(canvas)
        self.assertGreater(total, 0)
        self.assertEqual(total, np.count_nonzero(frame), f"clipped: {text!r} at {org}")

    def test_long_text_stays_inside(self):
        for text in LONG:
            for org in [(10, 28), (10, H - 12), (600, 14), (600, H - 2)]:
                for scale in (0.5, 0.8, 0.9):
                    with self.subTest(text=text[:20], org=org, scale=scale):
                        self.check(text, org, scale)

    def test_returns_last_baseline(self):
        frame = np.zeros((H, W, 3), np.uint8)
        self.assertEqual(put_text(frame, "Hi", (10, 40), (255, 255, 255)), 40)
        self.assertGreater(put_text(frame, PHONE_WARNING, (10, 40), (255, 255, 255)), 40)


if __name__ == "__main__":
    unittest.main()
