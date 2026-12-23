# Financial RAG Assistant

Ứng dụng Streamlit hỏi đáp báo cáo tài chính bằng tiếng Việt và tiếng Anh. Dự án phục vụ học tập và trình diễn RAG, không cung cấp khuyến nghị đầu tư cá nhân.

## Kiến trúc

```text
PDF / TXT / MD / HTML
  → kiểm tra, trích xuất và làm sạch
  → chunk theo trang (400 ký tự, overlap 80)
  → Sentence Transformers trên CPU
  → ChromaDB cục bộ (vector, văn bản, metadata)

Câu hỏi → embedding → cosine + tìm từ khóa → lọc ngưỡng, Top-K
  → các đoạn được truy xuất → Groq → kiểm tra nhãn trích dẫn
  → câu trả lời và nguồn trong Streamlit
```

Model embedding duy nhất là `paraphrase-multilingual-MiniLM-L12-v2`. Lần đầu cần Internet để tải model từ Hugging Face. Cache nằm trong `data/model-cache`. Sau khi tải, embedding chạy cục bộ. Groq là dịch vụ duy nhất sinh câu trả lời. Khi hỏi, ứng dụng gửi câu hỏi và các chunk được truy xuất đến Groq. Hãy cân nhắc quyền chia sẻ dữ liệu trước khi sử dụng tài liệu riêng tư.

Truy xuất kết hợp khoảng cách cosine với điểm từ khóa BM25, mở rộng một số thuật ngữ tài chính Việt–Anh và ưu tiên cụm từ gần số liệu. Với câu hỏi so sánh nhận diện được nhiều tài liệu, kết quả được xen kẽ theo tài liệu. Điểm hiển thị là **cosine distance** (1 − cosine similarity), càng thấp càng gần. Thứ hạng kết hợp có thể khác thứ tự distance. Top-K mặc định là 8. Ngưỡng mặc định 0,65 có thể điều chỉnh trong Sidebar.

## Cấu trúc

```text
app.py                         giao diện
config.py                      cấu hình
services/                      trích xuất, chunk, embedding, Chroma, retrieval, Groq, pipeline
utils/                         kiểm tra file, ngôn ngữ, thuật ngữ
evaluation/                    bộ câu hỏi và công cụ đánh giá
tests/                         kiểm thử
data/                          cache model
chroma_db/                     cơ sở dữ liệu cục bộ
.env.example                   mẫu cấu hình
```

## Cài đặt trên Windows

Cài Python 3.10, mở PowerShell tại thư mục dự án và chạy

```powershell
py -3.10 -m venv .venv310
.\.venv310\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Nếu máy không có Python Launcher, dùng đường dẫn đến Python 3.10 thay cho `py -3.10`. Điền khóa từ [Groq Console](https://console.groq.com/keys) và tên model được tài khoản hỗ trợ vào `.env`.

```dotenv
GROQ_API_KEY=your_api_key
GROQ_MODEL=openai/gpt-oss-20b
```

Tên model trên là ví dụ cấu hình. Kiểm tra danh sách model trong tài khoản Groq và đổi nếu cần. Không đưa `.env` vào Git.

## Chạy ứng dụng

```powershell
.\.venv310\Scripts\python.exe -m streamlit run app.py
```

Mở địa chỉ localhost được hiển thị. Chọn nhiều PDF có lớp văn bản, TXT, MD hoặc HTML ở Sidebar, sau đó bấm **Nạp tài liệu**. Mỗi file tối đa 50 MB. File văn bản cần UTF-8. File trùng nội dung được nhận diện bằng SHA-256. Chọn tài liệu cần truy vấn hoặc để trống để tìm trong tất cả.

Chọn Auto Detect, Vietnamese hoặc English. Ví dụ có thể hỏi “What are the main financial indicators of BIDV in 2024?” hoặc “Giải thích các rủi ro tín dụng trong báo cáo JPMorgan”. Mở phần đoạn truy xuất để xem văn bản gốc, trang PDF, chunk ID và distance. Nút xóa tài liệu xóa các chunk liên quan và làm sạch lịch sử phiên. Lịch sử cũng có thể xóa riêng.

Để chạy thử nhanh, bấm **Nạp tài liệu mẫu** (`sample_data/`, công ty và số liệu giả định). Dữ liệu đã nạp bằng phiên bản cũ cần được nạp lại.

## Kiểm thử

```powershell
.\.venv310\Scripts\python.exe -m pytest -q
```

Kiểm thử thường dùng mock cho Groq và không cần khóa. Để chạy thêm kiểm thử tích hợp với hai báo cáo thật, đặt đường dẫn rồi chạy lại Pytest

```powershell
$env:RAG_TEST_JPM = "C:\path\CORP 10K 2024 - FINAL.pdf"
$env:RAG_TEST_BIDV = "C:\path\BIDV.pdf"
.\.venv310\Scripts\python.exe -m pytest -q
```

Bài tích hợp này tải model cục bộ, lập chỉ mục hai PDF, truy xuất chéo ngôn ngữ, kiểm tra prompt bằng Groq mock, mở lại và xóa dữ liệu Chroma. Không gọi API trả phí.

Đánh giá truy xuất độc lập

```powershell
.\.venv310\Scripts\python.exe -m evaluation.run --jpm "C:\path\CORP 10K 2024 - FINAL.pdf" --bidv "C:\path\BIDV.pdf"
```

Kết quả chi tiết được ghi vào `work/evaluation-results.json`. Xem `evaluation/REPORT.md` và `evaluation/cases.json` để biết phương pháp, trang tham chiếu và kết quả lần chạy ban đầu.

## Giới hạn

- PDF scan không được OCR. PDF BID được cung cấp không có lớp văn bản trên cả 86 trang.
- Bảng và bố cục nhiều cột có thể bị sai thứ tự khi trích xuất. Luôn đối chiếu trang gốc khi dùng số liệu.
- Nhận diện ngôn ngữ dựa trên dấu tiếng Việt và từ phổ biến, có thể sai với câu ngắn hoặc không dấu.
- Model embedding chỉ đọc 128 token đầu mỗi chunk. Chunk 400 ký tự được chọn để hạn chế bị cắt, nhưng đoạn nhiều số vẫn có thể vượt. Kiểm tra bằng `python -m evaluation.check_tokens đường_dẫn_file`.
- Mỗi câu hỏi được xử lý độc lập, không dùng lịch sử hội thoại. Hãy nêu đủ tên công ty và năm.
- Truy xuất chéo ngôn ngữ và câu hỏi so sánh có thể bỏ sót nguồn. Ngưỡng distance không bảo đảm tính liên quan.
- Nhãn trích dẫn được kiểm tra có tồn tại trong context. Việc nội dung từng phát biểu được nguồn chứng minh vẫn cần đánh giá.
- Chưa kiểm thử Groq thật khi không có API key. Trạng thái cấu hình trong giao diện chưa xác nhận kết nối.
- Dữ liệu và Chroma được lưu chung trên máy, không có đăng nhập hay phân quyền.
