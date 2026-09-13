"""
main_spatial_ui_demo.py
--------------------
DEMO MILESTONE #2 + NOTEPAD + SPEAK BOARD: Spatial UI + bảng ghi chú viết
bằng ngón tay + bảng câu nói nhanh (đọc to bằng giọng máy).

Phân vai 2 tay (đã chốt, không đổi trừ khi bạn yêu cầu):
  - TAY PHẢI = cursor (con trỏ)
        Point (chỉ ngón trỏ duỗi) -> đầu ngón trỏ trở thành vị trí cursor
        Pinch                     -> "click" vào nút đang hover (ở màn hình
                                      menu/speak), hoặc "hạ bút vẽ" (ở màn
                                      hình Notepad)
  - TAY TRÁI = điều khiển menu / Notepad / Speak
        Snap  -> Ở màn hình camera (IDLE/MENU): mở/đóng menu (toggle).
                 Ở Notepad/Speak: THOÁT về camera.
        Fist  -> Ở màn hình camera: đóng menu NGAY LẬP TỨC nếu đang mở
                 ("phanh an toàn"). Không có tác dụng trong Notepad/Speak.
        Giữ Open palm 0.8 giây -> XÓA HẾT bảng vẽ (chỉ có tác dụng trong
                 Notepad).

MÀN HÌNH (4 trạng thái, biến `mode`):
    "IDLE"    : chỉ có camera, không có gì khác hiện lên
    "MENU"    : camera + panel menu (LIGHT / NOTEPAD / SPEAK) ở góc màn hình
    "NOTEPAD" : hiện giấy vẽ thay cho camera (camera vẫn chạy ngầm để đọc
                cử chỉ tay, chỉ không hiển thị lên màn hình nữa)
    "SPEAK"   : camera + panel các câu nói nhanh; chọn 1 câu -> hiện chữ to
                giữa màn hình + đọc to bằng giọng máy (pyttsx3, offline)

BẢN SỬA LỖI "ĐỨT NÉT KHI VẼ" + MƯỢT HÓA NHẬN DIỆN TAY:
  1) is_pinching_now giờ dùng hàm is_pinching() (hand_utils.py) có HYSTERESIS
     (2 ngưỡng khác nhau cho bắt đầu/kết thúc pinch) thay vì so 1 ngưỡng duy
     nhất, để tránh Pinch bị "nhấp nháy" khi pinch_ratio dao động sát ngưỡng
     -> không còn bị ngắt nét vẽ thành nhiều đoạn rời rạc một cách oan uổng.
  2) Thêm "khoảng đệm mất dấu tay" (MAX_MISSING_RIGHT_FRAMES): nếu MediaPipe
     chỉ mất dấu tay phải trong vài frame liên tiếp (do tay di chuyển
     nhanh/mờ ảnh), hệ thống giữ nguyên vị trí cursor + trạng thái pinch cũ
     thay vì lập tức "nhấc bút" giữa chừng. Chỉ khi mất dấu tay QUÁ LÂU
     (vượt ngưỡng) mới thật sự coi là tay đã rời khỏi khung hình.
  3) Thêm LandmarkSmoother (hand_utils.py): làm mượt world_landmarks của MỖI
     TAY riêng, NGAY TRƯỚC KHI đưa vào detect_gesture()/is_pinching(), giúp
     Point/Pinch/Fist/Open palm ổn định hơn, đỡ nhấp nháy/nhầm lẫn qua lại do
     nhiễu nhỏ giữa các frame — kể cả khi dùng Pinch để click (MENU/SPEAK)
     lẫn Pinch để vẽ (NOTEPAD). CHỦ Ý KHÔNG áp dụng cho SnapDetector (vẫn
     luôn nhận hand dict GỐC), vì Snap là chuyển động rất nhanh, làm mượt sẽ
     làm mất tín hiệu bung ngón tay cần thiết để nhận diện.
"""

import cv2

from hand_utils import (
    HandTracker, detect_gesture, is_pinching, WRIST,
    GestureStabilizer, CursorSmoother, LandmarkSmoother,
)
from snap_detector import SnapDetector, HoldGestureDetector
from spatial_ui import SpatialMenu
from notepad import Notepad
from speak_board import SpeakBoard

INDEX_TIP = 8

# 4 câu nói nhanh do bạn chọn — mỗi câu là 1 tuple (label, spoken):
#   label  = chữ HIỂN THỊ lên nút/màn hình, viết KHÔNG DẤU (OpenCV không vẽ
#            được dấu tiếng Việt)
#   spoken = câu ĐẦY ĐỦ DẤU, chỉ dùng để đưa cho bộ đọc giọng (TTS) đọc lên
# Sửa list này nếu muốn đổi/thêm câu sau này.
QUICK_PHRASES = [
    ("Co", "Có"),
    ("Khong", "Không"),
    ("Can giup do", "Cần giúp đỡ"),
    ("Doi", "Đói"),
]

# Màu landmark dots — nhỏ và dịu mắt (chỉ vẽ khi đang ở màn hình camera,
# không vẽ khi đang ở trong Notepad)
LANDMARK_DOT_COLOR = (140, 140, 145)
LANDMARK_DOT_RADIUS = 2

# Số frame liên tiếp tối đa CHO PHÉP mất dấu tay phải mà vẫn coi là "tạm
# thời", chưa reset cursor/kết thúc nét vẽ. Với webcam ~30 FPS, 5 frame
# tương đương khoảng 150ms — đủ để bỏ qua các lần mất dấu chớp nhoáng do
# chuyển động nhanh, nhưng không quá lâu để cursor bị "đứng hình" rõ rệt.
MAX_MISSING_RIGHT_FRAMES = 5


def get_hand_by_label(hands, label):
    """Tìm tay có nhãn "Left" hoặc "Right" trong danh sách hands. Trả về
    None nếu không có tay đó trong frame hiện tại."""
    for hand in hands:
        if hand["type"] == label:
            return hand
    return None


def main():
    tracker = HandTracker(model_path="hand_landmarker.task")
    snap_detector = SnapDetector()

    # Mỗi tay có 1 GestureStabilizer riêng vì tay trái/phải đang làm 2 việc
    # khác nhau (menu/notepad vs. cursor) — không nên dùng chung 1 bộ lọc.
    right_gesture_stabilizer = GestureStabilizer(history_size=6, min_agreement=4)
    left_gesture_stabilizer = GestureStabilizer(history_size=6, min_agreement=4)
    cursor_smoother = CursorSmoother(smoothing_factor=0.4)

    # Làm mượt world_landmarks TRƯỚC KHI đưa vào detect_gesture/pinch_ratio/
    # is_pinching, giúp Pinch/Point/Fist ổn định hơn, đỡ nhầm lẫn qua lại do
    # nhiễu nhỏ giữa các frame. Mỗi tay 1 instance riêng (xem giải thích chi
    # tiết trong class LandmarkSmoother, hand_utils.py). KHÔNG dùng cho
    # SnapDetector (Snap cần dữ liệu chuyển động nhanh, chưa làm mượt).
    left_landmark_smoother = LandmarkSmoother(smoothing_factor=0.5)
    right_landmark_smoother = LandmarkSmoother(smoothing_factor=0.5)

    # Dùng lại HoldGestureDetector để phát hiện "giữ Open palm 0.8 giây" ->
    # xóa bảng vẽ trong Notepad.
    clear_hold_detector = HoldGestureDetector(target_gesture="Open palm", hold_time=0.8)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Không mở được webcam. Kiểm tra lại camera index hoặc quyền truy cập.")
        return

    # SpatialMenu và Notepad đều cần biết kích thước khung hình, nên đọc
    # trước 1 frame để lấy frame_width/frame_height.
    ok, first_frame = cap.read()
    if not ok:
        print("Không đọc được frame đầu tiên từ camera.")
        return
    frame_height, frame_width = first_frame.shape[:2]

    menu = SpatialMenu(buttons=["LIGHT", "NOTEPAD", "SPEAK"], frame_width=frame_width, frame_height=frame_height)
    notepad = Notepad(frame_width=frame_width, frame_height=frame_height)
    speak_board = SpeakBoard(QUICK_PHRASES, frame_width=frame_width, frame_height=frame_height)

    if speak_board.has_tts():
        print(f"[TTS] Da tim thay giong doc. Giong tieng Viet: {'CO' if speak_board.has_vietnamese_voice() else 'KHONG (se doc bang giong khac)'}")
    else:
        print("[TTS] May khong co giong doc nao, SPEAK van hien chu to nhung se khong co am thanh.")

    mode = "IDLE"       # "IDLE" | "MENU" | "NOTEPAD" | "SPEAK"
    light_on = False    # trạng thái demo cho nút LIGHT (chưa nối IoT thật)

    # Trạng thái pinch của FRAME TRƯỚC — cần thiết cho cả edge-trigger
    # (click/vẽ) lẫn hysteresis trong is_pinching().
    was_pinching = False

    # Vị trí cursor gần nhất còn "đáng tin" — dùng để "đóng băng" tạm thời
    # khi mất dấu tay phải trong thời gian ngắn (xem MAX_MISSING_RIGHT_FRAMES).
    last_cursor_pos = None
    missing_right_frames = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)  # lật kiểu gương cho dễ điều khiển

        hands = tracker.process(frame)

        right_hand = get_hand_by_label(hands, "Right")  # tay cursor
        left_hand = get_hand_by_label(hands, "Left")     # tay điều khiển menu/notepad

        # ---------- Vẽ landmark lên camera (chỉ khi KHÔNG ở trong Notepad) ----------
        if mode != "NOTEPAD":
            for hand in hands:
                for (x, y) in hand["pixels"]:
                    cv2.circle(frame, (x, y), LANDMARK_DOT_RADIUS, LANDMARK_DOT_COLOR, -1, cv2.LINE_AA)

        # ---------- TAY TRÁI: điều khiển menu / notepad ----------
        left_status_text = "Left: (khong thay tay)"
        if left_hand is not None:
            # Bản world_landmarks ĐÃ LÀM MƯỢT, chỉ dùng cho detect_gesture()
            # (Fist/Open palm cần ổn định). SnapDetector bên dưới vẫn luôn
            # nhận left_hand GỐC (chưa làm mượt) — xem giải thích trong
            # LandmarkSmoother (hand_utils.py) vì sao không được làm mượt Snap.
            left_hand_smoothed = dict(left_hand)
            left_hand_smoothed["world_landmarks"] = left_landmark_smoother.update(left_hand["world_landmarks"])

            raw_left_gesture = detect_gesture(left_hand_smoothed)
            left_gesture = left_gesture_stabilizer.update(raw_left_gesture)
            left_status_text = f"Left: {left_gesture or '...'}"

            if mode in ("NOTEPAD", "SPEAK"):
                was_in_mode = mode  # ghi lại trước khi có thể bị đổi, để in chữ debug cho đúng
                # Trong Notepad/Speak: Snap = thoát về camera
                if snap_detector.update(left_hand):
                    mode = "IDLE"
                    left_status_text += f"  -> SNAP! thoat {was_in_mode}"
                # Giữ Open palm 0.8s để xóa hết chỉ có ý nghĩa trong Notepad
                if was_in_mode == "NOTEPAD" and clear_hold_detector.update(raw_left_gesture):
                    notepad.clear()
                    left_status_text += "  -> XOA het bang ve"
            else:
                # Ở camera (IDLE/MENU): Snap toggle menu, Fist đóng menu ngay
                if snap_detector.update(left_hand):
                    mode = "MENU" if mode == "IDLE" else "IDLE"
                    menu.is_open = (mode == "MENU")
                    left_status_text += "  -> SNAP! toggle menu"

                if left_gesture == "Fist":
                    mode = "IDLE"
                    menu.close()
        else:
            snap_detector.reset()
            left_landmark_smoother.reset()

        # ---------- TAY PHẢI: tính cursor_pos + is_pinching_now ----------
        # Tách riêng bước "đọc tay" khỏi bước "xử lý click/vẽ" bên dưới, để
        # có thể áp dụng "khoảng đệm mất dấu tay" một cách gọn gàng.
        cursor_pos = None
        is_pinching_now = False
        right_status_text = "Right: (khong thay tay)"

        if right_hand is not None:
            missing_right_frames = 0

            # Bản world_landmarks ĐÃ LÀM MƯỢT, dùng cho detect_gesture() và
            # is_pinching() bên dưới — xem giải thích trong LandmarkSmoother
            # (hand_utils.py). Vị trí cursor (pixel) KHÔNG bị ảnh hưởng bởi
            # bước này, vẫn tính riêng như cũ (xem raw_x/raw_y bên dưới).
            right_hand_smoothed = dict(right_hand)
            right_hand_smoothed["world_landmarks"] = right_landmark_smoother.update(right_hand["world_landmarks"])

            raw_right_gesture = detect_gesture(right_hand_smoothed)
            right_gesture = right_gesture_stabilizer.update(raw_right_gesture)
            right_status_text = f"Right: {right_gesture or '...'}"

            # Cursor bám theo đầu ngón trỏ. Luôn cập nhật CursorSmoother (để
            # trạng thái làm mượt liên tục, không bị "giật" khi đổi qua lại
            # giữa các mode), nhưng CHỈ DÙNG kết quả đã làm mượt khi ở Notepad
            # (cần nét vẽ mượt, chấp nhận trễ 1 chút). Ở MENU thì dùng thẳng
            # vị trí ngón tay THẬT (chưa làm mượt) để bấm nút phản hồi ngay
            # lập tức — nếu dùng cursor đã làm mượt, lúc bạn Pinch ngay khi
            # vừa đưa tay tới nút, cursor hiển thị có thể còn đang "đuổi theo"
            # chưa kịp tới đúng vị trí nút, khiến hệ thống tưởng bạn chưa
            # hover vào nút nên bỏ qua click.
            raw_x, raw_y = right_hand["pixels"][INDEX_TIP]
            smoothed_x, smoothed_y = cursor_smoother.update(raw_x, raw_y)
            if mode in ("MENU", "SPEAK"):
                # MENU và SPEAK đều là màn hình "bấm nút rời rạc" -> ưu tiên
                # phản hồi tức thì, dùng vị trí ngón tay THẬT (xem giải thích
                # chi tiết ở comment phía trên phần khai báo biến raw_x/raw_y).
                cursor_pos = (int(raw_x), int(raw_y))
            else:
                cursor_pos = (int(smoothed_x), int(smoothed_y))
            last_cursor_pos = cursor_pos

            is_pinching_now = is_pinching(right_hand_smoothed, was_pinching)

        else:
            missing_right_frames += 1
            if missing_right_frames <= MAX_MISSING_RIGHT_FRAMES and last_cursor_pos is not None:
                # Mất dấu tay TẠM THỜI (vài frame) -> giữ nguyên vị trí cursor
                # và trạng thái pinch cũ, KHÔNG kết thúc nét vẽ ngay, để nét
                # vẽ không bị đứt đoạn khi tay chỉ "chớp mắt" mất dấu.
                cursor_pos = last_cursor_pos
                is_pinching_now = was_pinching
                right_status_text = "Right: (mat dau tam thoi, giu nguyen)"
            else:
                # Mất tay quá lâu -> reset thật sự
                cursor_smoother.reset()
                right_landmark_smoother.reset()
                last_cursor_pos = None
                if mode == "NOTEPAD" and was_pinching:
                    notepad.end_stroke()
                was_pinching = False
                is_pinching_now = False

        # ---------- Xử lý click (MENU) / vẽ (NOTEPAD) dựa trên cursor_pos + is_pinching_now ----------
        is_clicking = is_pinching_now

        if cursor_pos is not None:
            if mode == "MENU":
                hovered = menu.get_hover(cursor_pos)
                if is_pinching_now and not was_pinching and hovered is not None:
                    if hovered == "LIGHT":
                        light_on = not light_on
                        print(f"[CLICK] LIGHT -> {'ON' if light_on else 'OFF'}")
                        right_status_text += f"  -> CLICK: LIGHT {'ON' if light_on else 'OFF'}"
                        # TODO (Phase 5/6): gửi lệnh IoT ở đây, ví dụ send_command("LIGHT_TOGGLE")
                    elif hovered == "NOTEPAD":
                        mode = "NOTEPAD"
                        menu.close()
                        print("[CLICK] Mo Notepad")
                        right_status_text += "  -> CLICK: NOTEPAD"
                    elif hovered == "SPEAK":
                        mode = "SPEAK"
                        menu.close()
                        print("[CLICK] Mo Speak Board")
                        right_status_text += "  -> CLICK: SPEAK"

            elif mode == "SPEAK":
                hovered = speak_board.get_hover(cursor_pos)
                if is_pinching_now and not was_pinching and hovered is not None:
                    speak_board.select(hovered)
                    print(f"[SPEAK] {hovered}")
                    right_status_text += f"  -> CLICK: {hovered}"

            elif mode == "NOTEPAD":
                is_hovering_save = notepad.get_hover_save_button(cursor_pos)
                if is_pinching_now and not was_pinching and is_hovering_save:
                    notepad.save()
                    right_status_text += "  -> CLICK: SAVE"
                elif is_hovering_save:
                    pass  # đang hover nút SAVE nhưng chưa pinch -> không vẽ đè lên nút
                else:
                    # Vẽ: bắt đầu nét mới khi Pinch vừa bắt đầu, vẽ tiếp khi
                    # đang giữ Pinch, kết thúc nét khi thả Pinch ra.
                    if is_pinching_now and not was_pinching:
                        notepad.start_stroke(cursor_pos)
                    elif is_pinching_now:
                        notepad.draw_to(cursor_pos)
                    elif was_pinching and not is_pinching_now:
                        notepad.end_stroke()

        was_pinching = is_pinching_now

        # ---------- Hiển thị ----------
        if mode == "NOTEPAD":
            is_hovering_save = notepad.get_hover_save_button(cursor_pos)
            display = notepad.draw(cursor_pos=cursor_pos, is_drawing=is_clicking and not is_hovering_save,
                                    is_hovering_save=is_hovering_save)
        else:
            if mode == "MENU":
                menu.draw(frame, cursor_pos=cursor_pos, is_clicking=is_clicking)
            elif mode == "SPEAK":
                speak_board.draw(frame, cursor_pos=cursor_pos)
            elif cursor_pos is not None:
                # IDLE nhưng vẫn còn thấy tay phải -> vẫn vẽ cursor nhẹ để dễ debug
                cv2.circle(frame, cursor_pos, 6, (225, 225, 225), 1, cv2.LINE_AA)
            display = frame

            cv2.putText(display, left_status_text, (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (225, 225, 225), 2)
            cv2.putText(display, right_status_text, (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (225, 225, 225), 2)
            cv2.putText(display, f"Mode: {mode}", (10, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (55, 150, 210), 2)

        cv2.imshow("Spatial UI Demo", display)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    tracker.close()


if __name__ == "__main__":
    main()