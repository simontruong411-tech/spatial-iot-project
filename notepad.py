"""
notepad.py
--------------------
"Bảng ghi chú viết bằng ngón tay" — một chức năng KHÔNG liên quan tới IoT,
nhắm tới mục đích hỗ trợ giao tiếp cho người khiếm thính/không nói được:
người dùng có thể "viết" hoặc vẽ trong không khí bằng ngón trỏ, rồi lưu lại
thành ảnh để cho người khác xem.

Class chính: Notepad
  - start_stroke(pos) / draw_to(pos) / end_stroke() : vẽ 1 nét liên tục
  - clear()                                          : xóa sạch bảng vẽ
  - save()                                           : lưu bảng vẽ thành PNG
  - get_hover_save_button(cursor_pos)                : có đang hover nút SAVE không
  - draw(cursor_pos, is_drawing)                      : trả về 1 frame để hiển thị
                                                        (giấy vẽ + toolbar + cursor)

THIẾT KẾ (đã thống nhất với user):
  - Canvas là 1 "tờ giấy" riêng (không phải video camera), có cùng kích
    thước với khung hình camera, để cursor tính toán tọa độ khớp nhau.
  - self.canvas chỉ chứa NÉT VẼ THẬT (không có cursor/toolbar) — để khi lưu
    file ra, ảnh sạch sẽ không dính cursor hay chữ hướng dẫn.
  - Mỗi frame, draw() tạo ra 1 BẢN SAO của canvas rồi mới vẽ thêm toolbar +
    cursor + chữ hướng dẫn lên bản sao đó để hiển thị — canvas gốc không đổi.

GHI CHÚ MÀU SẮC: OpenCV dùng BGR (Blue, Green, Red), không phải RGB.
"""

import os
import time

import cv2
import numpy as np

# --- Bảng màu (BGR) — giữ cùng tông trầm/hiện đại với spatial_ui.py ---
COLOR_CANVAS_BG = (35, 34, 32)        # nền giấy: charcoal hơi ấm, không phải đen tuyền
COLOR_PEN = (225, 225, 225)           # màu nét vẽ: off-white
PEN_THICKNESS = 4

COLOR_TOOLBAR_BORDER = (75, 75, 80)
COLOR_ACCENT = (55, 150, 210)         # màu nhấn ấm (muted amber) khi hover/thông báo
COLOR_TEXT_HINT = (150, 150, 155)     # chữ hướng dẫn, màu dịu để không chiếm chú ý

SAVE_BUTTON_SIZE = (110, 44)          # (width, height)
SAVE_BUTTON_MARGIN = 20


class Notepad:
    def __init__(self, frame_width, frame_height, save_dir="drawings"):
        self.width = frame_width
        self.height = frame_height
        self.save_dir = save_dir

        # canvas: chỉ chứa nét vẽ thật, KHÔNG vẽ cursor/toolbar lên đây
        self.canvas = np.full((frame_height, frame_width, 3), COLOR_CANVAS_BG, dtype=np.uint8)

        self._prev_point = None  # điểm trước đó của nét đang vẽ, None = chưa "hạ bút"

        # Nút SAVE đặt ở góc trên-trái của giấy (góc trên-phải để dành cho
        # trường hợp sau này bạn muốn thêm nút khác)
        bw, bh = SAVE_BUTTON_SIZE
        self.save_button_rect = (SAVE_BUTTON_MARGIN, SAVE_BUTTON_MARGIN, bw, bh)

        self._save_message = ""
        self._save_message_until = 0.0

    # -- Vẽ nét --------------------------------------------------------------
    def start_stroke(self, pos):
        """Gọi khi Pinch VỪA bắt đầu (bắt đầu 1 nét mới)."""
        self._prev_point = (int(pos[0]), int(pos[1]))

    def draw_to(self, pos):
        """Gọi mỗi frame trong lúc đang giữ Pinch để vẽ tiếp nét hiện tại."""
        current_point = (int(pos[0]), int(pos[1]))
        if self._prev_point is not None:
            cv2.line(self.canvas, self._prev_point, current_point,
                      COLOR_PEN, PEN_THICKNESS, cv2.LINE_AA)
        self._prev_point = current_point

    def end_stroke(self):
        """Gọi khi Pinch VỪA thả ra (kết thúc nét hiện tại)."""
        self._prev_point = None

    def clear(self):
        """Xóa sạch bảng vẽ — dùng cho gesture 'giữ Open palm 0.8 giây'."""
        self.canvas[:] = COLOR_CANVAS_BG
        self._prev_point = None

    # -- Lưu file -------------------------------------------------------------
    def save(self):
        os.makedirs(self.save_dir, exist_ok=True)
        filename = f"notepad_{time.strftime('%Y%m%d_%H%M%S')}.png"
        path = os.path.join(self.save_dir, filename)
        cv2.imwrite(path, self.canvas)

        self._save_message = f"Da luu: {filename}"
        self._save_message_until = time.time() + 2.5
        return path

    # -- Tương tác với nút SAVE ------------------------------------------------
    def get_hover_save_button(self, cursor_pos):
        if cursor_pos is None:
            return False
        x, y = cursor_pos
        bx, by, bw, bh = self.save_button_rect
        return bx <= x <= bx + bw and by <= y <= by + bh

    # -- Hiển thị ---------------------------------------------------------------
    def draw(self, cursor_pos=None, is_drawing=False, is_hovering_save=False):
        """
        Trả về 1 frame để cv2.imshow(), gồm: bản sao canvas + toolbar (nút
        SAVE) + cursor (bút) + vài dòng chữ hướng dẫn nhỏ ở dưới cùng.
        KHÔNG sửa self.canvas — canvas gốc chỉ chứa nét vẽ thật.
        """
        display = self.canvas.copy()

        # -- Nút SAVE --
        bx, by, bw, bh = self.save_button_rect
        border_color = COLOR_ACCENT if is_hovering_save else COLOR_TOOLBAR_BORDER
        text_color = COLOR_ACCENT if is_hovering_save else COLOR_PEN
        cv2.rectangle(display, (bx, by), (bx + bw, by + bh), border_color, 2)
        cv2.putText(display, "SAVE", (bx + 20, by + bh // 2 + 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, text_color, 1, cv2.LINE_AA)

        # -- Cursor (bút) --
        if cursor_pos is not None:
            cx, cy = int(cursor_pos[0]), int(cursor_pos[1])
            if is_drawing:
                # Đang vẽ: chấm đặc để thấy rõ "đầu bút đang chạm giấy"
                cv2.circle(display, (cx, cy), PEN_THICKNESS, COLOR_ACCENT, -1, cv2.LINE_AA)
            else:
                # Không vẽ: vòng tròn viền mảnh, bán trong suốt ("tàng hình")
                overlay = display.copy()
                cv2.circle(overlay, (cx, cy), 10, COLOR_PEN, 1, cv2.LINE_AA)
                cv2.addWeighted(overlay, 0.55, display, 0.45, 0, display)

        # -- Chữ thông báo "Đã lưu: ..." (hiện tạm vài giây rồi tự ẩn) --
        if self._save_message and time.time() < self._save_message_until:
            cv2.putText(display, self._save_message, (bx, by + bh + 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_ACCENT, 1, cv2.LINE_AA)

        # -- Chữ hướng dẫn nhỏ ở dưới cùng, để không quên thao tác --
        hint = "Tay trai: Snap = thoat  |  giu Open palm 0.8s = xoa het"
        cv2.putText(display, hint, (SAVE_BUTTON_MARGIN, self.height - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_TEXT_HINT, 1, cv2.LINE_AA)

        return display