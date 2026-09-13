"""
speak_board.py
--------------------
"Bảng câu nói nhanh" — một chức năng KHÔNG liên quan tới IoT, cùng hướng
accessibility với notepad.py: người dùng chọn 1 câu có sẵn bằng Point+Pinch,
hệ thống hiện chữ to lên màn hình VÀ đọc to câu đó lên bằng giọng máy (Text-
to-Speech). Ý tưởng: hỗ trợ giao tiếp không lời (ví dụ cho người không nói
được) — máy "nói hộ" thay vì phải gõ chữ.

Class chính: SpeakBoard
  - get_hover(cursor_pos)   : trả về câu đang được hover, hoặc None
  - select(phrase)          : chọn 1 câu -> hiện chữ to + đọc to (nếu máy có
                              giọng đọc)
  - draw(frame, cursor_pos) : vẽ panel các câu + cursor + chữ to lên frame

VỀ TEXT-TO-SPEECH — 2 CÁCH ĐỌC (backend), tự động chọn cái tốt nhất máy có:

  1) WinRT (Windows.Media.SpeechSynthesis) — CÁCH CHÍNH, ưu tiên dùng trước.
     Đây là API mới hơn mà Windows 11 dùng để chạy các giọng đọc "Natural"
     (ví dụ giọng "Microsoft An" tiếng Việt cài qua Settings > Time & Language
     > Speech). Cần cài thêm các gói (không có sẵn trong Python):
         pip install winrt-Windows.Media.SpeechSynthesis
         pip install winrt-Windows.Storage.Streams
         pip install winrt-Windows.Foundation
         pip install winrt-Windows.Foundation.Collections
     (đã được xác nhận hoạt động qua script check_onecore_voice.py, tìm thấy
     và đọc thành công bằng giọng "Microsoft An (vi-VN)").
     Cách hoạt động: dò qua SpeechSynthesizer.all_voices tìm giọng có
     language bắt đầu bằng "vi" (tiếng Việt), tổng hợp câu cần đọc thành dữ
     liệu âm thanh WAV trong bộ nhớ (KHÔNG lưu ra file), rồi phát bằng
     winsound.PlaySound (thư viện có sẵn của Python trên Windows, không cần
     cài thêm).

  2) pyttsx3 — CÁCH DỰ PHÒNG, chỉ dùng khi KHÔNG có WinRT (ví dụ máy chưa cài
     đủ 4 gói ở trên, hoặc không tìm thấy giọng tiếng Việt qua WinRT).
     pyttsx3 dùng giọng SAPI5 "kiểu cũ" (Settings > Speech > giọng cổ điển),
     THƯỜNG KHÔNG THẤY được giọng "Natural" tiếng Việt hiện đại — đây chính
     là lý do phải chuyển sang WinRT ở trên. Giữ lại cách này chỉ để chương
     trình vẫn đọc được (dù có thể bằng giọng tiếng Anh) trên máy chưa cài
     WinRT, thay vì im lặng hoàn toàn.

  Nếu máy KHÔNG có driver TTS nào cả (cả WinRT lẫn pyttsx3 đều không dùng
  được): code BẮT lỗi, chỉ tắt tính năng đọc giọng chứ KHÔNG làm crash
  chương trình — chữ to vẫn hiện bình thường trên màn hình.

  Việc đọc giọng luôn chạy trên 1 THREAD RIÊNG (không phải thread chính đang
  xử lý camera), để không làm video bị khựng/đứng hình trong lúc máy đang đọc.

  LỖI ĐÃ BIẾT CỦA pyttsx3 (đã sửa trong bản này): nếu dùng CHUNG 1 engine rồi
  gọi engine.runAndWait() nhiều lần từ CÁC THREAD khác nhau, engine có thể
  "bị đơ" ngay sau lần đọc đầu tiên. Cách khắc phục: mỗi lần cần đọc, TẠO MỘT
  ENGINE MỚI ngay bên trong thread đang đọc, dùng xong thì bỏ. Áp dụng
  nguyên tắc "tạo mới mỗi lần dùng" này cho CẢ 2 backend (WinRT cũng tạo mới
  1 SpeechSynthesizer() cho mỗi câu, không giữ lại dùng chung).
"""

import asyncio
import threading
import time

import cv2

# --- Backend 1 (ưu tiên): WinRT — xem giải thích ở đầu file ---
try:
    from winrt.windows.media.speechsynthesis import SpeechSynthesizer as _WinrtSpeechSynthesizer
    from winrt.windows.storage.streams import DataReader as _WinrtDataReader
    _WINRT_AVAILABLE = True
except ImportError:
    _WINRT_AVAILABLE = False

try:
    import winsound
    _WINSOUND_AVAILABLE = True
except ImportError:
    _WINSOUND_AVAILABLE = False

# --- Backend 2 (dự phòng): pyttsx3 ---
try:
    import pyttsx3
    _PYTTSX3_AVAILABLE = True
except ImportError:
    _PYTTSX3_AVAILABLE = False

# --- Bảng màu (BGR) — giữ cùng tông trầm/hiện đại với spatial_ui.py ---
COLOR_PANEL_BG = (45, 45, 48)
PANEL_BG_ALPHA = 0.75
COLOR_BORDER_IDLE = (75, 75, 80)
COLOR_TEXT = (225, 225, 225)
COLOR_ACCENT = (55, 150, 210)

# Chữ to hiện giữa màn hình khi vừa chọn xong 1 câu
BIG_TEXT_COLOR = (55, 150, 210)
BIG_TEXT_DURATION = 3.0  # giây


class SpeakBoard:
    def __init__(self, phrases, frame_width, frame_height,
                 panel_width=170, button_height=56, margin=24, gap=8,
                 vertical_bias=0.5):
        """
        phrases: list các tuple (label, spoken) — ví dụ:
            [("Co", "Có"), ("Khong", "Không"), ("Can giup do", "Cần giúp đỡ")]

        LÝ DO TÁCH LÀM 2 CHỮ RIÊNG:
          - label   : chữ HIỂN THỊ lên nút/màn hình, nên viết KHÔNG DẤU. Font
                      vẽ chữ mặc định của OpenCV (cv2.FONT_HERSHEY_SIMPLEX)
                      KHÔNG hỗ trợ dấu tiếng Việt — nếu label có dấu, chữ vẽ
                      ra sẽ bị lỗi/ô vuông. Đây cũng là lý do mọi chữ debug
                      khác trong project đều viết không dấu.
          - spoken  : câu ĐẦY ĐỦ DẤU, chỉ đưa cho bộ đọc giọng (TTS) đọc lên,
                      KHÔNG hiện lên màn hình — để máy phát âm tiếng Việt
                      đúng hơn.

        Bố trí giống hệt SpatialMenu: xếp dọc thành 1 panel ở bên phải màn
        hình. vertical_bias (0.0 = mép trên, 1.0 = mép dưới, 0.5 = canh giữa
        theo chiều dọc, mặc định) — xem giải thích chi tiết trong
        SpatialMenu (spatial_ui.py), dùng chung nguyên tắc để 2 panel LIGHT/
        NOTEPAD/SPEAK và Speak Board luôn nằm cùng 1 vị trí quen thuộc.
        """
        self.frame_width = frame_width
        self.frame_height = frame_height

        self._buttons = []
        x1 = frame_width - panel_width - margin

        num_buttons = len(phrases)
        total_buttons_height = num_buttons * button_height + max(0, num_buttons - 1) * gap
        available_height = frame_height - 2 * margin
        y_start = margin + max(0, available_height - total_buttons_height) * vertical_bias

        y = y_start
        for label, spoken in phrases:
            self._buttons.append({
                "label": label,
                "spoken": spoken,
                "rect": (x1, int(y), panel_width, button_height),
            })
            y += button_height + gap
        panel_bottom = y - gap
        self._panel_rect = (x1, int(y_start), panel_width, int(panel_bottom - y_start))

        # -- Text-to-Speech --
        # self._backend: "winrt" | "pyttsx3" | None (None = không đọc được)
        self._backend = None
        self._voice_info = None          # dùng cho backend "winrt"
        self._voice_id = None            # dùng cho backend "pyttsx3"
        self._found_vietnamese_voice = False
        self._tts_lock = threading.Lock()
        self._is_speaking = False

        if _WINRT_AVAILABLE and _WINSOUND_AVAILABLE:
            voice = self._find_vietnamese_voice_winrt()
            if voice is not None:
                self._voice_info = voice
                self._backend = "winrt"
                self._found_vietnamese_voice = True

        if self._backend is None and _PYTTSX3_AVAILABLE:
            # QUAN TRỌNG: KHÔNG giữ lại 1 engine dùng chung cho mọi lần đọc
            # (xem giải thích "LỖI ĐÃ BIẾT" ở đầu file). Ở đây chỉ tạo 1
            # engine TẠM THỜI để: (1) kiểm tra máy có đọc được không, (2) dò
            # tìm sẵn giọng tiếng Việt nếu có, rồi HỦY engine này ngay.
            try:
                probe_engine = pyttsx3.init()
                self._voice_id = self._find_vietnamese_voice_pyttsx3(probe_engine)
                self._backend = "pyttsx3"
                probe_engine.stop()
            except Exception:
                # Máy không có driver TTS nào -> tắt tính năng đọc giọng,
                # chương trình vẫn chạy bình thường, chỉ không có âm thanh.
                self._backend = None

        self._last_phrase = ""
        self._display_until = 0.0

    def _find_vietnamese_voice_winrt(self):
        """
        Dò qua toàn bộ giọng đọc "Natural"/OneCore mà Windows đang có (thông
        qua WinRT), tìm giọng nào có 'language' bắt đầu bằng "vi" (tiếng
        Việt, ví dụ "vi-VN"). Trả về giọng tìm thấy (1 đối tượng VoiceInfo
        của WinRT), hoặc None nếu không tìm thấy hoặc có lỗi.
        """
        try:
            all_voices = _WinrtSpeechSynthesizer.all_voices
            for v in all_voices:
                if v.language.lower().startswith("vi"):
                    return v
        except Exception:
            pass
        return None

    def _find_vietnamese_voice_pyttsx3(self, engine):
        """
        Bản dự phòng của việc dò giọng tiếng Việt, dùng riêng cho backend
        pyttsx3 (chỉ chạy khi máy KHÔNG có WinRT). pyttsx3 dùng giọng SAPI5
        "kiểu cũ" nên thường sẽ KHÔNG tìm thấy giọng tiếng Việt hiện đại —
        khi đó trả về None, các lần đọc sau dùng giọng mặc định của máy (vẫn
        đọc được, chỉ không đúng giọng Việt).
        """
        try:
            voices = engine.getProperty("voices")
        except Exception:
            return None

        for voice in voices:
            info_parts = [voice.id or "", getattr(voice, "name", "") or ""]
            languages = getattr(voice, "languages", None) or []
            for lang in languages:
                # 'languages' đôi khi là bytes, đôi khi là str tùy hệ điều hành
                info_parts.append(lang.decode("utf-8", errors="ignore") if isinstance(lang, bytes) else str(lang))
            info = " ".join(info_parts).lower()

            if "vietnam" in info or "vi-vn" in info or "vi_vn" in info:
                return voice.id
        return None

    def has_vietnamese_voice(self):
        """Cho biết máy có tìm thấy giọng tiếng Việt cài sẵn hay không — dùng
        để hiện gợi ý cho user biết chất lượng đọc giọng sẽ như thế nào."""
        return self._found_vietnamese_voice

    def has_tts(self):
        """Cho biết máy hiện tại có đọc giọng được hay không (để hiện gợi ý)."""
        return self._backend is not None

    def get_hover(self, cursor_pos):
        if cursor_pos is None:
            return None
        cx, cy = cursor_pos
        for btn in self._buttons:
            x, y, w, h = btn["rect"]
            if x <= cx <= x + w and y <= cy <= y + h:
                return btn["label"]
        return None

    def _speak_winrt(self, phrase):
        """Tổng hợp `phrase` thành âm thanh WAV (trong bộ nhớ, KHÔNG lưu ra
        file) bằng WinRT rồi phát bằng winsound. Chạy đồng bộ (blocking) —
        hàm gọi nó (_speak_in_background) đã tự chạy trên thread riêng."""

        async def synth_to_bytes():
            synth = _WinrtSpeechSynthesizer()
            if self._voice_info is not None:
                synth.voice = self._voice_info
            stream = await synth.synthesize_text_to_stream_async(phrase)
            size = stream.size
            reader = _WinrtDataReader(stream)
            await reader.load_async(size)
            data = bytearray(size)
            reader.read_bytes(data)
            return bytes(data)

        try:
            wav_bytes = asyncio.run(synth_to_bytes())
            winsound.PlaySound(wav_bytes, winsound.SND_MEMORY | winsound.SND_NODEFAULT)
        except Exception:
            pass

    def _speak_pyttsx3(self, phrase):
        try:
            # Tạo engine MỚI ngay tại đây, dùng xong rồi bỏ — xem giải thích
            # "LỖI ĐÃ BIẾT" ở đầu file: KHÔNG dùng lại 1 engine cũ giữa nhiều
            # lần đọc khác nhau, nếu không lần đọc thứ 2 trở đi có thể không
            # có tác dụng gì cả.
            engine = pyttsx3.init()
            engine.setProperty("rate", 165)
            if self._voice_id:
                engine.setProperty("voice", self._voice_id)
            engine.say(phrase)
            engine.runAndWait()
            engine.stop()
        except Exception:
            pass

    def _speak_in_background(self, phrase):
        def run():
            with self._tts_lock:
                self._is_speaking = True
                if self._backend == "winrt":
                    self._speak_winrt(phrase)
                elif self._backend == "pyttsx3":
                    self._speak_pyttsx3(phrase)
                self._is_speaking = False

        threading.Thread(target=run, daemon=True).start()

    def select(self, label):
        """
        Gọi khi Pinch VỪA chọn xong 1 câu (truyền vào `label` — đúng chữ
        get_hover() trả về, KHÔNG DẤU): hiện chữ to (bản không dấu, để vẽ
        đúng bằng OpenCV) + đọc to bản CÓ DẤU tương ứng (nếu máy có TTS).
        """
        spoken = label
        for btn in self._buttons:
            if btn["label"] == label:
                spoken = btn["spoken"]
                break

        self._last_phrase = label
        self._display_until = time.time() + BIG_TEXT_DURATION

        # Nếu máy đang đọc câu trước dở dang thì bỏ qua yêu cầu đọc mới, để
        # tránh 2 câu chồng tiếng lên nhau nghe rối. Chữ to vẫn luôn hiện.
        if self._backend is not None and not self._is_speaking:
            self._speak_in_background(spoken)

    def draw(self, frame, cursor_pos=None):
        """Vẽ panel các câu + cursor + chữ to (nếu vừa chọn) lên frame."""
        hovered_label = self.get_hover(cursor_pos)

        px, py, pw, ph = self._panel_rect
        overlay = frame.copy()
        cv2.rectangle(overlay, (px, py), (px + pw, py + ph), COLOR_PANEL_BG, -1)
        cv2.addWeighted(overlay, PANEL_BG_ALPHA, frame, 1 - PANEL_BG_ALPHA, 0, frame)

        for btn in self._buttons:
            x, y, w, h = btn["rect"]
            is_hover = btn["label"] == hovered_label
            border_color = COLOR_ACCENT if is_hover else COLOR_BORDER_IDLE
            text_color = COLOR_ACCENT if is_hover else COLOR_TEXT

            cv2.rectangle(frame, (x, y), (x + w, y + h), border_color, 2)

            text_size = cv2.getTextSize(btn["label"], cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)[0]
            text_x = x + (w - text_size[0]) // 2
            text_y = y + (h + text_size[1]) // 2
            cv2.putText(frame, btn["label"], (text_x, text_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, text_color, 1, cv2.LINE_AA)

        if cursor_pos is not None:
            cx, cy = int(cursor_pos[0]), int(cursor_pos[1])
            color = COLOR_ACCENT if hovered_label is not None else COLOR_TEXT
            cv2.circle(frame, (cx, cy), 10, color, 1, cv2.LINE_AA)
            cv2.circle(frame, (cx, cy), 2, color, -1, cv2.LINE_AA)

        # Chữ to hiển thị giữa màn hình sau khi vừa chọn 1 câu
        if self._last_phrase and time.time() < self._display_until:
            text_size = cv2.getTextSize(self._last_phrase, cv2.FONT_HERSHEY_SIMPLEX, 1.4, 3)[0]
            text_x = (self.frame_width - text_size[0]) // 2
            text_y = self.frame_height // 2
            cv2.putText(frame, self._last_phrase, (text_x, text_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.4, BIG_TEXT_COLOR, 3, cv2.LINE_AA)

        return hovered_label