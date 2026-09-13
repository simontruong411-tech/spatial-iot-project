"""
check_onecore_voice.py
--------------------
Script KIỂM TRA RIÊNG (không phải file chính thức của project).

Mục đích: pyttsx3 không thấy được giọng "Natural" (OneCore) mà Windows 11
cài qua Settings > Time & Language > Speech (đã xác nhận qua
check_tts_voices.py — máy bạn chỉ có David/Zira tiếng Anh). Script này thử
dùng một API KHÁC của Windows (gọi là WinRT — Windows Runtime), API mà chính
Windows dùng để chạy các giọng "Natural" đó, để tìm và đọc thử giọng tiếng
Việt.

TRƯỚC KHI CHẠY, cài thêm 3 gói này (khác với pyttsx3):
    pip install winrt-Windows.Media.SpeechSynthesis winrt-Windows.Storage.Streams winrt-Windows.Foundation

Cách chạy: mở file này trong PyCharm, bấm Run.

QUAN TRỌNG: đây là API khá mới, mình chưa có máy Windows để tự test trực
tiếp. Nếu script báo lỗi, ĐỪNG lo — cứ copy nguyên đoạn lỗi (chữ đỏ) gửi lại,
mình sẽ dựa vào đó để sửa cho đúng. Không có gì sai nếu phải thử 2-3 lần.
"""

import asyncio
import os
import tempfile


def main():
    try:
        from winrt.windows.media.speechsynthesis import SpeechSynthesizer
        from winrt.windows.storage.streams import DataReader
    except ImportError as e:
        print("LOI: chua cai du goi winrt can thiet.")
        print("Chay lenh nay trong Terminal roi thu lai:")
        print("    pip install winrt-Windows.Media.SpeechSynthesis winrt-Windows.Storage.Streams")
        print(f"(chi tiet loi: {e})")
        return

    async def run():
        synth = SpeechSynthesizer()

        # Liet ke toan bo giong OneCore/Natural ma Windows dang co.
        # Luu y: day la 1 THUOC TINH (property), khong phai ham, nen KHONG
        # co dau ngoac () o cuoi (khac voi lan truoc bi loi vi minh doan
        # nham la ham get_all_voices()).
        try:
            all_voices = SpeechSynthesizer.all_voices
        except AttributeError:
            # Neu ten thuoc tinh nay cung khong dung, in ra toan bo ten
            # thuoc tinh/ham co chua chu "voice" de biet ten dung la gi,
            # roi gui lai cho minh doan nay.
            print("LOI: khong tim thay thuoc tinh 'all_voices'.")
            print("Danh sach cac ten co lien quan toi 'voice' tim thay tren may ban:")
            for name in dir(SpeechSynthesizer):
                if "voice" in name.lower():
                    print(f"    {name}")
            print("Gui lai danh sach nay cho minh de minh sua ten cho dung.")
            return

        print(f"Tim thay {len(all_voices)} giong (OneCore/Natural) tren may ban:\n")

        vietnamese_voice = None
        for v in all_voices:
            print(f"- display_name = {v.display_name}")
            print(f"  language     = {v.language}")
            print(f"  id           = {v.id}")
            print()
            if v.language.lower().startswith("vi"):
                vietnamese_voice = v

        if vietnamese_voice is None:
            print("KHONG tim thay giong nao co language bat dau bang 'vi'.")
            print("Neu ban thay giong tieng Viet trong danh sach tren nhung")
            print("language khong bat dau bang 'vi', gui lai cho minh dong")
            print("'language = ...' cua giong do de minh sua dieu kien loc.")
            return

        print(f"=> Se dung giong: {vietnamese_voice.display_name} ({vietnamese_voice.language})")
        synth.voice = vietnamese_voice

        text = "Xin chào, đây là bài kiểm tra giọng đọc tiếng Việt."
        print(f"Dang doc thu: \"{text}\" ...")

        stream = await synth.synthesize_text_to_stream_async(text)
        size = stream.size
        reader = DataReader(stream)
        await reader.load_async(size)
        data = bytearray(size)
        reader.read_bytes(data)

        tmp_path = os.path.join(tempfile.gettempdir(), "check_onecore_voice_test.wav")
        with open(tmp_path, "wb") as f:
            f.write(bytes(data))
        print(f"Da luu file am thanh test tai: {tmp_path}")

        import winsound
        winsound.PlaySound(tmp_path, winsound.SND_FILENAME)
        print("Da phat xong. Neu ban nghe duoc giong tieng Viet -> THANH CONG!")

    asyncio.run(run())


if __name__ == "__main__":
    main()