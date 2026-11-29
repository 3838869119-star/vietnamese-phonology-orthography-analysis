"""
Computational Linguistics Mini-Research:
Quantitative Tone Distribution, Telex Encoding Overhead, and Cross-Lingual
Structural Comparison (Vietnamese Chữ Quốc Ngữ vs. Chinese Hanzi)

Author: Yuxuan Chen (陈雨瑄)
"""

import re
import unicodedata
from collections import Counter
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

# ==============================================================================
# 1. Parallel Corpus (Vietnamese vs. Chinese)
#    Topic: Typology, Six-Tone Phonology, Sino-Vietnamese Strata & Script History
# ==============================================================================

VIETNAMESE_CORPUS = """
Tiếng Việt là ngôn ngữ chính thức của Việt Nam và thuộc ngữ hệ Nam Á. Về mặt loại hình học ngôn ngữ,
tiếng Việt là một ngôn ngữ đơn lập điển hình, nghĩa là các từ không biến đổi hình thái theo thì,
số ít hay số nhiều như các ngôn ngữ Ấn-Âu. Thay vào đó, trật tự từ và các hư từ đóng vai trò quyết định
trong việc biểu đạt ý nghĩa ngữ pháp.

Một đặc điểm nổi bật của tiếng Việt là hệ thống sáu thanh điệu chuẩn theo phương ngữ Hà Nội:
thanh ngang, thanh huyền, thanh sắc, thanh hỏi, thanh ngã và thanh nặng. Thanh điệu không chỉ phân biệt
cao độ mà còn mang các đặc trưng thanh quản như giọng kẹt hay tắc thanh hầu. Chỉ cần thay đổi thanh điệu,
một âm tiết cơ bản như ma có thể mang sáu nghĩa hoàn toàn khác nhau: ma, mà, má, mả, mã, mạ.

Về mặt lịch sử từ vựng và chữ viết, tiếng Việt lưu giữ nhiều tầng văn hóa sâu sắc. Khoảng sáu mươi
phần trăm từ vựng tiếng Việt hiện đại có nguồn gốc Hán-Việt, được du nhập qua hàng nghìn năm giao lưu
lịch sử và văn hóa. Trước thế kỷ hai mươi, người Việt sử dụng chữ Hán trong hành chính, khoa cử và
văn học bác học, đồng thời sáng tạo ra chữ Nôm dựa trên cấu trúc ký tự Hán để ghi âm tiếng nói bản địa.
Tại Văn Miếu - Quốc Tử Giám hay đền Ngọc Sơn bên hồ Hoàn Kiếm ở Hà Nội, du khách ngày nay vẫn có thể
chiêm ngưỡng những tấm bia tiến sĩ và hoành phi câu đối bằng chữ Hán cổ kính.

Từ thế kỷ mười bảy, chữ Quốc ngữ sử dụng bảng chữ cái Latinh kết hợp hệ thống dấu phụ đã được hình thành
và dần trở thành chữ viết phổ thông. Bảng chữ cái tiếng Việt gồm hai mươi chín chữ cái, trong đó có
mười hai nguyên âm và mười bảy phụ âm, loại bỏ các chữ cái f, j, w, z trong từ thuần Việt. Trong kỷ nguyên
số, kiểu gõ Telex cho phép người dùng nhập các ký tự có dấu mũ và dấu thanh thông qua chuỗi phím ASCII
tiêu chuẩn một cách nhanh chóng và hiệu quả.
"""

CHINESE_CORPUS = """
越南语是越南的官方语言，属于南亚语系。从语言类型学来看，越南语是一种典型的孤立语，
这意味着词语不会像印欧语系那样根据时态、单数或复数发生词形屈折变化。相反，词序和虚词
在表达语法意义时起着决定性作用。

越南语的一个显著特征是以河内方言为标准的六声调系统：平声、玄声、锐声、问声、跌声和重声。
声调不仅区分音高轨迹，还携带紧喉或声门塞音等发声态特征。仅仅改变声调，一个基础音节就能
表达六个完全不同的词义。

在词汇与文字历史层面，越南语保留了深厚的文化层积。现代越南语中约有百分之六十的词汇属于
汉越词，这些词汇在数千年的历史与文化交流中逐步融入。二十世纪以前，越南在行政、科举与
典籍中长期使用汉字，同时借用汉字偏旁结构创制了记录本土口语的字喃。如今在河内文庙国子监
以及还剑湖畔的玉山祠，人们依然可以看到古朴的汉字进士题名碑与匾额楹联。

自十七世纪起，采用拉丁字母并结合附加变音符号的国语字逐步形成，并最终成为现代通用文字。
越南语字母表包含二十九个字母，其中包括十二个元音和十七个辅音，本土词中不使用 f、j、w、z
四个字母。在数字时代，Telex 输入法使人们能够通过标准 ASCII 键盘按键序列高效输入带有
变音帽与声调符号的复杂字符。
"""

TONE_ORDER = ["ngang", "huyen", "sac", "hoi", "nga", "nang"]
TONE_LABELS_EN = {
    "ngang": "Ngang\n(Level)",
    "huyen": "Huyen\n(Falling `)",
    "sac": "Sac\n(Rising ´)",
    "hoi": "Hoi\n(Dipping ̉)",
    "nga": "Nga\n(Creaky ˜)",
    "nang": "Nang\n(Glottal .)",
}

PRECOMPOSED_TONE_MAP = {
    "à": "huyen", "ằ": "huyen", "ầ": "huyen", "è": "huyen", "ề": "huyen",
    "ì": "huyen", "ò": "huyen", "ồ": "huyen", "ờ": "huyen", "ù": "huyen",
    "ừ": "huyen", "ỳ": "huyen",
    "á": "sac", "ắ": "sac", "ấ": "sac", "é": "sac", "ế": "sac",
    "í": "sac", "ó": "sac", "ố": "sac", "ớ": "sac", "ú": "sac",
    "ứ": "sac", "ý": "sac",
    "ả": "hoi", "ẳ": "hoi", "ẩ": "hoi", "ẻ": "hoi", "ể": "hoi",
    "ỉ": "hoi", "ỏ": "hoi", "ổ": "hoi", "ở": "hoi", "ủ": "hoi",
    "ử": "hoi", "ỷ": "hoi",
    "ã": "nga", "ẵ": "nga", "ẫ": "nga", "ẽ": "nga", "ễ": "nga",
    "ĩ": "nga", "õ": "nga", "ỗ": "nga", "ỡ": "nga", "ũ": "nga",
    "ữ": "nga", "ỹ": "nga",
    "ạ": "nang", "ặ": "nang", "ậ": "nang", "ẹ": "nang", "ệ": "nang",
    "ị": "nang", "ọ": "nang", "ộ": "nang", "ợ": "nang", "ụ": "nang",
    "ự": "nang", "ỵ": "nang",
}

VIETNAMESE_VOWELS = set("aăâeêioôơuưyAĂÂEÊIOÔƠUƯY")

TELEX_BASE_MAP = {
    "ă": "aw", "â": "aa", "ê": "ee", "ô": "oo", "ơ": "ow", "ư": "uw", "đ": "dd",
    "Ă": "AW", "Â": "AA", "Ê": "EE", "Ô": "OO", "Ơ": "OW", "Ư": "UW", "Đ": "DD",
}

TELEX_TONE_SUFFIX = {
    "ngang": "", "huyen": "f", "sac": "s", "hoi": "r", "nga": "x", "nang": "j",
}


def detect_token_tone(token: str) -> str:
    low = token.lower()
    for ch in low:
        if ch in PRECOMPOSED_TONE_MAP:
            return PRECOMPOSED_TONE_MAP[ch]
    nfd = unicodedata.normalize("NFD", low)
    for ch in nfd:
        code = ord(ch)
        if code == 0x0300:
            return "huyen"
        if code == 0x0301:
            return "sac"
        if code == 0x0309:
            return "hoi"
        if code == 0x0303:
            return "nga"
        if code == 0x0323:
            return "nang"
    if any(ch in VIETNAMESE_VOWELS for ch in low):
        return "ngang"
    return "non_syllable"


def simulate_telex_keystrokes(token: str) -> str:
    tone = detect_token_tone(token)
    if tone == "non_syllable":
        return token
    nfc = unicodedata.normalize("NFC", token)
    base_chars = []
    for ch in nfc:
        if ch.lower() in PRECOMPOSED_TONE_MAP:
            nfd = unicodedata.normalize("NFD", ch)
            stripped = "".join(
                c for c in nfd if ord(c) not in {0x0300, 0x0301, 0x0309, 0x0303, 0x0323}
            )
            base_chars.append(unicodedata.normalize("NFC", stripped))
        else:
            base_chars.append(ch)
    expanded = "".join(TELEX_BASE_MAP.get(c, c) for c in "".join(base_chars))
    return f"{expanded}{TELEX_TONE_SUFFIX[tone]}"


def analyze_corpus(vn_text: str, zh_text: str) -> dict:
    vn_tokens = re.findall(r"[A-Za-zÀ-ỹĂăÂâĐđÊêÔôƠơƯư]+", vn_text)
    zh_chars = re.findall(r"[\u4e00-\u9fff]", zh_text)

    tone_counts = Counter()
    syllables = []
    diacritic_vowel_count = 0
    total_vowel_chars = 0

    for tok in vn_tokens:
        t = detect_token_tone(tok)
        if t != "non_syllable":
            tone_counts[t] += 1
            syllables.append(tok)
        for ch in tok.lower():
            if ch in VIETNAMESE_VOWELS or ch in PRECOMPOSED_TONE_MAP:
                total_vowel_chars += 1
                if ch not in set("aeiouy"):
                    diacritic_vowel_count += 1

    telex_seqs = [simulate_telex_keystrokes(s) for s in syllables]
    raw_len = sum(len(s) for s in syllables)
    telex_len = sum(len(seq) for seq in telex_seqs)

    vn_types = set(s.lower() for s in syllables)
    zh_types = set(zh_chars)

    return {
        "vn_syllable_count": len(syllables),
        "vn_unique_syllables": len(vn_types),
        "vn_ttr": round(len(vn_types) / len(syllables), 3),
        "tone_counts": {k: tone_counts[k] for k in TONE_ORDER},
        "tone_pcts": {k: round(tone_counts[k] / len(syllables) * 100, 2) for k in TONE_ORDER},
        "raw_chars": raw_len,
        "telex_keys": telex_len,
        "telex_expansion": round(telex_len / raw_len, 3),
        "diacritic_vowel_pct": round(diacritic_vowel_count / total_vowel_chars * 100, 2),
        "zh_char_count": len(zh_chars),
        "zh_unique_chars": len(zh_types),
        "zh_ttr": round(len(zh_types) / len(zh_chars), 3),
    }


if __name__ == "__main__":
    results = analyze_corpus(VIETNAMESE_CORPUS, CHINESE_CORPUS)
    print("Summary:", results)
