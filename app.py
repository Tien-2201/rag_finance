import streamlit as st

from config import DEFAULT_MAX_DISTANCE, DEFAULT_TOP_K, GROQ_API_KEY, GROQ_MODEL, SAMPLE_FILE
from services.embedding_service import EmbeddingService
from services.llm_service import GroqService, LLMError
from services.rag_pipeline import RAGPipeline
from services.retrieval_service import RetrievalService
from services.vector_store import VectorStore

st.set_page_config(page_title="Financial RAG Assistant", page_icon="📚", layout="wide")


@st.cache_resource
def resources():
    store = VectorStore()
    embedder = EmbeddingService()
    return store, RAGPipeline(embedder, store, RetrievalService(embedder, store),
                              GroqService(GROQ_API_KEY, GROQ_MODEL))


def markdown_safe(text):
    # Streamlit coi "$...$" là công thức toán, làm hỏng các số tiền USD.
    return text.replace("$", "\\$")


def show_answer(result):
    if result.get("error"):
        st.error(result["answer"])
    else:
        st.markdown(markdown_safe(result["answer"]))
    show_sources(result)


def ingest_file(name, data):
    try:
        with st.spinner(f"Đang xử lý {name}…"):
            count = pipeline.ingest(name, data)
        st.success(f"{name} · {count} chunks")
    except ValueError as exc:
        st.warning(f"{name}: {exc}")
    except Exception:
        st.error(f"Không xử lý được {name}. Kiểm tra model embedding và ChromaDB.")


def show_sources(result):
    if result.get("context"):
        with st.expander("Ngữ cảnh gửi đến LLM (bước Augmentation)"):
            st.code(result["context"], language=None, wrap_lines=True)
    if result["sources"]:
        st.markdown("**Nguồn được trích dẫn / Cited sources**")
        for source in result["sources"]:
            meta = source["metadata"]
            page = f" · PDF p. {meta['page']}" if "page" in meta else ""
            st.caption(f"[{source['label']}] {meta['filename']} · Chunk {meta['chunk_id']}{page}")
    if result["retrieved"]:
        with st.expander("Đoạn truy xuất / Retrieved passages"):
            for i, row in enumerate(result["retrieved"], 1):
                meta = row["metadata"]
                st.markdown(f"**[S{i}]**")
                st.text(f"{meta['filename']} | Chunk {meta['chunk_id']} | cosine distance {row['distance']:.4f}")
                if "page" in meta:
                    st.caption(f"PDF page {meta['page']}")
                st.text(row["text"])


st.title("Financial RAG Assistant")
st.caption("Hỏi đáp tài liệu tài chính Việt – Anh · Financial document Q&A")
st.session_state.setdefault("messages", [])

try:
    store, pipeline = resources()
    documents = store.documents()
except Exception:
    st.error("Không truy cập được ChromaDB. Kiểm tra quyền ghi và thư mục chroma_db.")
    st.stop()

with st.sidebar:
    st.header("Tài liệu")
    uploads = st.file_uploader("Chọn PDF, TXT, MD hoặc HTML", type=["pdf", "txt", "md", "html", "htm"],
                               accept_multiple_files=True, max_upload_size=50)
    if st.button("Nạp tài liệu", disabled=not uploads, width="stretch"):
        for upload in uploads:
            ingest_file(upload.name, upload.getvalue())
        documents = store.documents()
    if st.button("Nạp tài liệu mẫu", width="stretch",
                 help="Báo cáo của một công ty giả định, dùng để chạy thử."):
        ingest_file(SAMPLE_FILE.name, SAMPLE_FILE.read_bytes())
        documents = store.documents()
    st.subheader("Tài liệu đã lưu")
    if not documents:
        st.caption("Chưa có tài liệu.")
    for doc in documents:
        st.text(f"{doc['filename']} · {doc['chunks']} chunks")
        if st.button("Xóa tài liệu", key=f"delete_{doc['document_id']}"):
            try:
                store.delete(doc["document_id"])
            except Exception:
                st.error("Không xóa được tài liệu.")
            else:
                st.session_state.messages = []
                st.rerun()
    names = {doc["document_id"]: doc["filename"] for doc in documents}
    selected = st.multiselect("Phạm vi tìm kiếm (trống = tất cả)", list(names),
                              format_func=lambda key: names.get(key, key))
    st.header("Thiết lập hỏi đáp")
    mode = st.selectbox("Ngôn ngữ trả lời", ["Auto Detect", "Vietnamese", "English"])
    k = st.slider("Top-K", 3, 10, DEFAULT_TOP_K)
    distance = st.slider("Cosine distance tối đa", 0.0, 2.0, DEFAULT_MAX_DISTANCE, 0.05,
                         help="Khoảng cách càng nhỏ càng gần. Ngưỡng này cần hiệu chỉnh theo dữ liệu.")
    st.caption("Cosine distance = 1 − cosine similarity. Giá trị thấp hơn thể hiện gần hơn. Thứ hạng kết hợp độ tương đồng và từ khóa.")
    st.subheader("Groq API")
    if GROQ_API_KEY and GROQ_MODEL:
        st.caption("Đã cấu hình khóa và model. Kết nối được kiểm tra khi hỏi.")
        if st.button("Kiểm tra kết nối Groq"):
            try:
                st.session_state["groq_status"] = (True, pipeline.llm.check_connection())
            except LLMError as exc:
                st.session_state["groq_status"] = (False, str(exc))
        if "groq_status" in st.session_state:
            ok, status = st.session_state["groq_status"]
            if ok:
                st.success(status)
            else:
                st.error(status)
    else:
        st.warning("Chưa cấu hình GROQ_API_KEY hoặc GROQ_MODEL trong .env.")
    if st.button("Xóa lịch sử hội thoại", width="stretch"):
        st.session_state.messages = []
        st.rerun()

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message["role"] == "assistant":
            show_answer(message["result"])
        else:
            st.markdown(markdown_safe(message["content"]))

if not documents:
    st.info("Tải tài liệu ở thanh bên, hoặc bấm **Nạp tài liệu mẫu** để chạy thử.")

with st.expander("Ứng dụng hoạt động thế nào? / Câu hỏi gợi ý"):
    st.markdown(
        "**Lập chỉ mục:** trích xuất văn bản → chia đoạn → embedding → lưu vào ChromaDB.\n\n"
        "**Hỏi đáp:** embedding câu hỏi → truy xuất đoạn liên quan (Retrieval) → ghép vào ngữ cảnh "
        "(Augmentation) → LLM trả lời kèm trích dẫn (Generation).\n\n"
        "Thử với tài liệu mẫu:\n"
        "- Doanh thu thuần năm 2025 của Minh An là bao nhiêu?\n"
        "- Công ty đang đối mặt với những rủi ro nào?\n"
        "- Giá cổ phiếu của công ty hôm nay là bao nhiêu? (tài liệu không có)")

if question := st.chat_input("Nhập câu hỏi bằng tiếng Việt hoặc tiếng Anh", disabled=not documents):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(markdown_safe(question))
    with st.chat_message("assistant"):
        try:
            with st.spinner("Đang truy xuất và tạo câu trả lời…"):
                result = pipeline.ask(question, mode, k, selected or None, distance)
            show_answer(result)
            st.session_state.messages.append({"role": "assistant", "content": result["answer"], "result": result})
        except Exception:
            st.error("Không hoàn thành truy xuất. Kiểm tra embedding và ChromaDB.")
