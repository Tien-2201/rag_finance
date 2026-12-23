"""Small bilingual query expansion vocabulary for lexical retrieval."""

PAIRS = [
    ("tổng tài sản", "total assets"),
    ("tiền gửi khách hàng", "customer deposits"),
    ("cho vay khách hàng", "customer loans"),
    ("vốn chủ sở hữu", "equity"),
    ("thu nhập hoạt động", "operating income"),
    ("chỉ số hoạt động cơ bản", "financial indicators"),
    ("hoạt động kinh doanh", "business activities"),
    ("rủi ro tín dụng", "credit risk credit and investment risk management"),
    ("rủi ro thanh khoản", "liquidity risk"),
    ("quản lý rủi ro", "risk management"),
    ("các rủi ro trọng yếu", "material risk factors"),
    ("rủi ro chính", "main risks"),
    ("financial activities", "hoạt động kinh doanh business segment results"),
    ("financial indicators", "chỉ số hoạt động cơ bản tổng tài sản tiền gửi khách hàng cho vay khách hàng vốn chủ sở hữu thu nhập hoạt động"),
    ("main risks", "risk factors các rủi ro trọng yếu"),
]


def expand_query(question: str) -> str:
    lower = question.casefold()
    additions = []
    for left, right in PAIRS:
        if left in lower:
            additions.append(right)
        elif right in lower:
            additions.append(left)
    return question + " " + " ".join(additions)
