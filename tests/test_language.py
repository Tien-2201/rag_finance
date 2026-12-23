import pytest

from utils.language_utils import answer_language, detect_language


@pytest.mark.parametrize("question,mode,expected", [
    ("BIDV có tổng tài sản bao nhiêu?", "Auto Detect", "vi"),
    ("What are the main credit risks?", "Auto Detect", "en"),
    ("Explain liquidity risk", "Vietnamese", "vi"),
    ("Báo cáo nói gì?", "English", "en"),
])
def test_language(question, mode, expected):
    assert answer_language(question, mode) == expected


def test_unaccented():
    assert detect_language("Tong tai san cua ngan hang la bao nhieu") == "vi"
