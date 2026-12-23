> Lưu ý: kết quả dưới đây đo với chunk 950 ký tự (phiên bản cũ). Cần chạy lại với chunk 400 ký tự trước khi đưa vào báo cáo.

# Kết quả đánh giá ban đầu

## Dữ liệu và phương pháp

- JPMorgan Chase Form 10-K 2024 (`CORP 10K 2024 - FINAL.pdf`) có 436 trang trích xuất được, 2.170 chunk.
- Báo cáo thường niên BIDV 2024 có 89/91 trang có văn bản, 501 chunk.
- PDF công bố BID 2024 có 0/86 trang trích xuất được. Ứng dụng từ chối với thông báo cần OCR.
- Hai tài liệu đầu được lập chỉ mục đầy đủ bằng model đa ngôn ngữ cục bộ và ChromaDB. Chạy 10 câu hỏi trong `cases.json`, Top-K 5, cosine distance tối đa 0,65.
- Trang là số trang PDF bắt đầu từ 1. Nhãn trang tham chiếu do người phát triển chọn từ nội dung đã đọc, chưa bao quát mọi trang liên quan. Precision dưới đây là tỷ lệ chunk trả về thuộc các trang tham chiếu. Recall là tỷ lệ trang tham chiếu xuất hiện ít nhất một lần. Hai số chỉ là chỉ báo theo trang, chưa đo mức liên quan của từng chunk.

| Câu | Trang truy xuất theo thứ tự | Precision theo trang | Recall trang |
|---|---|---:|---:|
| 1 | B16, B75, B5, B26, B5 | 0,20 | 1,00 |
| 2 | B16, B17, B3, B82, B75 | 0,20 | 1,00 |
| 3 | B32, B52, B36, B83, B42 | Chưa gán | Chưa gán |
| 4 | J337, J54, J12, J346, J95 | 0,20 | 1,00 |
| 5 | J119, J51, J66, J97, J98 | 0,20 | 1,00 |
| 6 | J113, B36, J72, B32, J72 | 0,40 | 0,25 |
| 7 | B64, B71, B69, B65, B54 | 0,00 | 0,00 |
| 8 | B29, B79, J98, J110, B90 | 0,40 | 1,00 |
| 9 | B6, B39, B9, B22, B23 | 0,20 | 1,00 |
| 10 | B88, B88, B88, B89, B88 | Chưa gán | Chưa gán |

B là BIDV, J là JPMorgan. Câu 3 là câu hỏi mở, cần gán nhãn chi tiết hơn. Câu 6 bỏ sót một số trang tham chiếu. Câu 7 chưa lấy được các trang rủi ro BIDV đã chọn và bộ tài liệu không có báo cáo Bank of America. Câu 9 có nhắc Ngân hàng Nhà nước Việt Nam ở trang 9, cần phân biệt ngân hàng trung ương với ngân hàng thương mại. Câu 10 vẫn lấy các đoạn không liên quan ở ngưỡng hiện tại. Chưa xác minh khả năng từ chối của Groq trên câu này.

## Các chiều đánh giá còn lại

- Context Precision và Recall ở mức nội dung cần người đánh giá đánh dấu từng chunk liên quan và từng ý bắt buộc. Dùng các trang và câu trả lời tham chiếu trong `cases.json` làm điểm bắt đầu.
- Answer Groundedness cần đối chiếu từng phát biểu của câu trả lời thật với context. Citation Accuracy cần kiểm tra cả nhãn và mức hỗ trợ của nguồn. Kiểm thử tự động hiện xác minh nhãn tồn tại và truyền đúng context vào Groq mock.
- Truy xuất chéo ngôn ngữ đã chạy với câu 2 và 5. Cả hai lấy được trang tham chiếu trong Top-5. Mẫu nhỏ này chưa đại diện cho chất lượng tổng thể.
- Chưa chạy Groq thật do không có `GROQ_API_KEY`. Các phép đo chất lượng câu trả lời và kiểm thử đầu cuối với Groq còn chờ khóa.

## Kiểm thử đã chạy

Pytest với đường dẫn hai báo cáo thật đạt 35 bài ở lần chạy tích hợp. Bài này dùng embedding thật, Chroma thật và Groq mock. Sau đó bổ sung bài kiểm thử giao diện upload và chat, chạy bộ mặc định đạt 35 bài và bỏ qua một bài tích hợp tùy chọn. Streamlit chạy trên localhost, Agent API trả trạng thái ready khi mở và đổi ngôn ngữ.

Groq mock bao phủ 401, 429, timeout, model không hợp lệ, lỗi mạng, thiếu nguồn và nguồn sai. Chưa xác minh model khả dụng trong tài khoản Groq.

## Kiểm tra lại trên Python 3.10

Python 3.10.7, Streamlit 1.65.0. Chạy Pytest với hai PDF thật đạt 37/37, Groq được mock. Bộ mặc định đạt 36 và bỏ qua 1 bài tích hợp. Khi thoát tiến trình tích hợp có cảnh báo cleanup từ pyreadline3 trên Windows, mã thoát vẫn là 0.
