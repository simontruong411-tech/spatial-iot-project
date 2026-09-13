"""
Test nhanh phần LOGIC THUẦN (không cần webcam thật) để kiểm tra hand_utils.py
và snap_detector.py hoạt động đúng, khớp với đúng cấu trúc `hand` dict thật
(HandTracker.process() trả về: type/landmarks/world_landmarks/pixels).
Không phải file chính thức của project, chỉ dùng để tự kiểm tra rồi có thể xóa.
"""

import time
from types import SimpleNamespace

from hand_utils import fingers_up, detect_gesture, palm_size, distance, WRIST
from snap_detector import SnapDetector, HoldGestureDetector


def lm(x, y, z=0.0):
    return SimpleNamespace(x=x, y=y, z=z)


def make_hand(world_overrides, label="Right"):
    """Tạo 1 hand dict giả với world_landmarks tùy chỉnh. landmarks/pixels
    không quan trọng cho các test logic này nên để tạm giống world."""
    world = [lm(0, 0, 0)] * 21
    world = list(world)
    base = {
        0: lm(0, 0, 0),      # wrist
        9: lm(0, 0.09, 0),   # middle_mcp -> palm_size = 0.09
        2: lm(0.03, 0.05, 0), 4: lm(0.08, 0.09, 0),    # thumb mcp/tip
        5: lm(0.02, 0.08, 0), 8: lm(0.03, 0.20, 0),    # index mcp/tip
        13: lm(-0.02, 0.08, 0), 16: lm(-0.03, 0.20, 0),  # ring mcp/tip
        17: lm(-0.04, 0.07, 0), 20: lm(-0.05, 0.17, 0),  # pinky mcp/tip
        12: lm(0.0, 0.22, 0),  # middle tip
    }
    base.update(world_overrides)
    for idx, point in base.items():
        world[idx] = point
    return {"type": label, "landmarks": world, "world_landmarks": world, "pixels": [(0, 0)] * 21}


print("=== TEST fingers_up / detect_gesture ===")
open_palm = make_hand({})
print("Open palm fingers:", fingers_up(open_palm), "-> gesture:", detect_gesture(open_palm))
assert detect_gesture(open_palm) == "Open palm"

fist = make_hand({4: lm(0.03, 0.06, 0), 8: lm(0.02, 0.09, 0), 12: lm(0.0, 0.10, 0),
                   16: lm(-0.02, 0.09, 0), 20: lm(-0.04, 0.08, 0)})
print("Fist fingers:", fingers_up(fist), "-> gesture:", detect_gesture(fist))
assert detect_gesture(fist) == "Fist"

point = make_hand({4: lm(0.03, 0.06, 0), 12: lm(0.0, 0.10, 0),
                    16: lm(-0.02, 0.09, 0), 20: lm(-0.04, 0.08, 0)})
print("Point fingers:", fingers_up(point), "-> gesture:", detect_gesture(point))
assert detect_gesture(point) == "Point"

pinch = make_hand({4: lm(0.03, 0.10, 0), 8: lm(0.031, 0.101, 0)})
print("Pinch -> gesture:", detect_gesture(pinch))
assert detect_gesture(pinch) == "Pinch"

print("palm_size(open_palm) =", palm_size(open_palm))

print("\n=== TEST SnapDetector (mô phỏng theo thời gian thực) ===")
snap = SnapDetector(cock_ratio=0.25, release_ratio=0.5, max_release_time=0.15, cooldown_sec=0.3)

# Bước 1: ép sát (cocked) -> ratio = 0.01/0.09 = 0.11 < 0.25
cocked_hand = make_hand({4: lm(0, 0, 0), 12: lm(0.01, 0, 0)})
r1 = snap.update(cocked_hand)
print("after cock  :", r1, "cocked=", snap._cocked)
assert r1 is False and snap._cocked is True

time.sleep(0.05)  # bật ra trong 50ms (< max_release_time=0.15s)
released_hand = make_hand({4: lm(0, 0, 0), 12: lm(0.06, 0, 0)})  # ratio = 0.67 > 0.5
r2 = snap.update(released_hand)
print("after release:", r2, "cocked=", snap._cocked)
assert r2 is True

print("\n=== TEST HoldGestureDetector ===")
hold = HoldGestureDetector(target_gesture="Open palm", hold_time=0.2)
print("frame1 (bat dau giu):", hold.update("Open palm"))
time.sleep(0.25)
print("frame2 (da giu du lau):", hold.update("Open palm"))

print("\nTẤT CẢ TEST LOGIC ĐỀU PASS ✅")