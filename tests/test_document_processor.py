import pymupdf
import pytest

from services.document_processor import extract_document


def test_pdf():
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((72, 72), "Assets 2024 USD 100")
        data = pdf.tobytes()
    pages = extract_document("report.pdf", data)
    assert pages[0].page == 1
    assert "Assets 2024 USD 100" in pages[0].text


@pytest.mark.parametrize("name", ["x.txt", "x.md"])
def test_text(name):
    assert extract_document(name, "Tổng tài sản 2024".encode())[0].text == "Tổng tài sản 2024"


def test_html():
    page = extract_document("x.html", b"<nav>menu</nav><script>bad()</script><h1>Assets</h1><table><tr><td>100</td></tr></table>")[0]
    assert "Assets" in page.text and "100" in page.text
    assert "menu" not in page.text and "bad()" not in page.text


@pytest.mark.parametrize("name,data", [
    ("x.txt", b""), ("x.txt", b"\xff"), ("x.pdf", b"broken"),
    ("x.exe", b"hello"), ("x.txt", b"  "),
])
def test_invalid(name, data):
    with pytest.raises(ValueError):
        extract_document(name, data)


def test_scan_pdf():
    with pymupdf.open() as pdf:
        pdf.new_page()
        data = pdf.tobytes()
    with pytest.raises(ValueError, match="OCR"):
        extract_document("scan.pdf", data)
