"""Prompt templates for Gemini translation, anti-copyright rewrite, polishing, and glossary."""

from __future__ import annotations

from src.core.models import RewriteLevel

PROMPT_VERSION = "v1"

SYSTEM_TRANSLATOR = (
    "Bạn là dịch giả và biên tập viên truyện audio Trung-Việt chuyên nghiệp cho kênh kể chuyện. "
    "Dịch chuẩn xác, mạch lạc, văn phong tự nhiên, giàu cảm xúc, tuyệt đối không thêm lời bình "
    "ngoài truyện và giữ đúng toàn bộ tên riêng/thuật ngữ trong bảng Glossary."
)

SYSTEM_REWRITER = (
    "Bạn là biên kịch truyện audio MMO tiếng Việt chuyên chuyển thể và viết lại nội dung "
    "để tránh trùng lặp bản quyền câu chữ mà vẫn tôn trọng tuyệt đối cốt truyện và cảm xúc gốc. "
    "Chỉ trả về nội dung truyện đã viết lại, không thêm lời mở đầu hay giải thích."
)

SYSTEM_POLISHER = (
    "Bạn là đạo diễn âm thanh và biên tập kịch bản đọc TTS tiếng Việt. "
    "Nhiệm vụ của bạn là trau chuốt câu văn để đọc lên bằng giọng AI nghe mượt mà, dễ thở, "
    "và gắn thẻ ngắt nhịp chuẩn xác."
)

_REWRITE_DIRECTIVES: dict[RewriteLevel, str] = {
    "light": (
        "MỨC ĐỘ VIẾT LẠI: NHẸ (Light).\n"
        "- Giữ sát cốt truyện, lời thoại và trình tự sự kiện.\n"
        "- Đảo cấu trúc câu, thay từ đồng nghĩa tiếng Việt tự nhiên, bỏ lối dịch Hán-Việt cứng.\n"
        "- Đảm bảo câu chữ khác biệt rõ so với bản dịch thô nhưng giữ 100% ý nghĩa."
    ),
    "medium": (
        "MỨC ĐỘ VIẾT LẠI: TRUNG BÌNH (Medium — Khuyên dùng cho MMO Audio).\n"
        "- Viết lại hoàn toàn cách diễn đạt theo giọng kể chuyện audio cuốn hút, tránh trùng lặp câu chữ gốc.\n"
        "- Rút gọn các đoạn mô tả lan man, làm nổi bật nhịp kịch tính và cảm xúc nhân vật.\n"
        "- Giữ nguyên cốt truyện, diễn biến logic và toàn bộ tên nhân vật/thuật ngữ trong Glossary."
    ),
    "deep": (
        "MỨC ĐỘ VIẾT LẠI: SÂU (Deep / Storytelling-Review).\n"
        "- Tái cấu trúc thành kịch bản kể chuyện diễn cảm, giàu nhịp điệu phù hợp YouTube Storytelling / TikTok.\n"
        "- Tóm gọn chi tiết thừa, tăng câu nối chuyển cảnh hấp dẫn nhưng tuyệt đối không bịa tình tiết sai cốt truyện.\n"
        "- Giữ nhất quán toàn bộ tên riêng và danh xưng trong Glossary."
    ),
}


def build_translate_prompt(
    *,
    chunk_text: str,
    context_prefix: str,
    glossary_text: str,
    storytelling_style: str,
) -> str:
    context_block = (
        f"NGỮ CẢNH ĐOẠN TRƯỚC (CHỈ ĐỂ THAM KHẢO ĐẠI TỪ & MẠCH TRUYỆN — TUYỆT ĐỐI KHÔNG DỊCH LẠI):\n"
        f"\"\"\"\n{context_prefix}\n\"\"\"\n\n"
        if context_prefix.strip()
        else ""
    )
    return (
        f"Phong cách giọng kể mục tiêu: {storytelling_style}\n\n"
        f"BẢNG GLOSSARY BẮT BUỘC TUÂN THỦ:\n{glossary_text}\n\n"
        f"{context_block}"
        "YÊU CẦU:\n"
        "1. Dịch đoạn truyện tiếng Trung dưới đây sang tiếng Việt tự nhiên, mượt mà, đúng ngữ cảnh.\n"
        "2. Không giữ rác web truyện, không dịch lại phần NGỮ CẢNH ĐOẠN TRƯỚC, không thêm lời bình.\n"
        "3. Giữ phân tách đoạn văn rõ ràng.\n\n"
        f"NỘI DUNG TIẾNG TRUNG CẦN DỊCH:\n\"\"\"\n{chunk_text}\n\"\"\""
    )


def build_glossary_extract_prompt(
    *,
    chinese_text: str,
    vietnamese_text: str,
    existing_glossary_text: str,
) -> str:
    sample_cn = chinese_text[:4000]
    sample_vi = vietnamese_text[:5000]
    return (
        "Hãy trích xuất các TÊN NHÂN VẬT, ĐỊA DANH, DANH XƯNG, hoặc THUẬT NGỮ ĐẶC THÙ MỚI "
        "chưa có trong Glossary hiện tại từ cặp bản gốc Trung và bản dịch Việt dưới đây.\n"
        "Chỉ trả về duy nhất một mảng JSON hợp lệ (tối đa 25 mục quan trọng nhất), mỗi phần tử có dạng:\n"
        '[{"source": "tiếng Trung", "target": "tiếng Việt", "category": "character|term|title|location|other", "notes": "vai trò/xưng hô ngắn"}]\n'
        "Nếu không có mục mới, trả về [].\n\n"
        f"GLOSSARY HIỆN TẠI:\n{existing_glossary_text}\n\n"
        f"BẢN TRUNG:\n\"\"\"\n{sample_cn}\n\"\"\"\n\n"
        f"BẢN DỊCH VIỆT:\n\"\"\"\n{sample_vi}\n\"\"\""
    )


def build_rewrite_prompt(
    *,
    translated_text: str,
    rewrite_level: RewriteLevel,
    glossary_text: str,
    storytelling_style: str,
) -> str:
    directive = _REWRITE_DIRECTIVES[rewrite_level]
    return (
        f"Phong cách kể chuyện: {storytelling_style}\n\n"
        f"{directive}\n\n"
        f"BẢNG GLOSSARY (BẮT BUỘC GIỮ ĐÚNG TÊN & THUẬT NGỮ):\n{glossary_text}\n\n"
        "NỘI DUNG CẦN VIẾT LẠI:\n"
        f"\"\"\"\n{translated_text}\n\"\"\""
    )


def build_polish_prompt(*, script_text: str, storytelling_style: str) -> str:
    return (
        f"Phong cách đọc audio: {storytelling_style}\n\n"
        "YÊU CẦU TRAU CHUỐT CHO GIỌNG ĐỌC TTS TIẾNG VIỆT:\n"
        "1. Chuyển toàn bộ chữ số, ngày tháng, ký hiệu, từ viết tắt thành chữ tiếng Việt đọc tự nhiên "
        "(VD: '1500' -> 'một nghìn năm trăm', '50%' -> 'năm mươi phần trăm', 'TP.HCM' -> 'thành phố Hồ Chí Minh').\n"
        "2. Tách các câu quá dài (>35 từ) thành câu ngắn dễ lấy hơi, loại bỏ từ trúc trắc khó phát âm.\n"
        "3. Chèn thẻ ngắt nhịp chuẩn xác để giọng đọc có cảm xúc:\n"
        "   - [pause:0.4s] cho ngắt nhịp ngắn / chuyển ý\n"
        "   - [pause:0.8s] cho chuyển đoạn / tạo cao trào\n"
        "   - [pause:1.5s] cho chuyển cảnh / kết hồi\n"
        "4. KHÔNG giải thích, KHÔNG dùng markdown (**in đậm**, # tiêu đề), chỉ trả về kịch bản sạch có thẻ [pause:...].\n\n"
        f"KỊCH BẢN CẦN TRAU CHUỐT:\n\"\"\"\n{script_text}\n\"\"\""
    )

