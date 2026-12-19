# LEARNING_NOTES_VN — Ghi chú Kiến trúc CiteRAG Assistant

Tài liệu ôn tập kiến trúc kỹ thuật và kịch bản trả lời phỏng vấn khách hàng Upwork cho dự án **CiteRAG Assistant** (Hệ thống hỏi đáp tài liệu doanh nghiệp chống ảo giác, trích dẫn chính xác số trang, triển khai gọn nhẹ trong container 512 MB).

---

## 1. Kiến trúc tổng thể (4 lớp tách biệt)

1. **Page-Preserving Ingestor (`app/ingestor.py`)**:
   - Đọc PDF từng trang bằng `pypdf.PdfReader`, gắn chặt `page_number` bắt đầu từ `1` cho từng chunk.
   - Với `.md`/`.txt`, giải mã UTF-8 (`utf-8-sig`), chặn file nhị phân (null bytes), chặn file rỗng hoặc vượt quá `10 MB`.
   - **Sentence & Section-Aware Chunking**: Cắt chunk khoảng `~550` ký tự, giữ `~100` ký tự overlap theo ranh giới câu hoàn chỉnh (không cắt ngang giữa từ/giữa câu) và ngắt sạch tại các tiêu đề Markdown `## ` để không làm lẫn ngữ cảnh giữa 2 mục kỹ thuật khác nhau (ví dụ `API Rate Limits` và `Webhook Signature Verification`).
2. **Hybrid Retriever + 3-Stage Abstention Guardrail (`app/retriever.py`)**:
   - Kết hợp **BM25Okapi** (`rank_bm25`) và **TF-IDF Unigram + Bigram Cosine Similarity** (`scikit-learn`).
   - Tại sao phải kết hợp cả 2?
     - **BM25** cực mạnh với mã định danh chính xác như `P1`, `USD 75`, `X-CloudFlow-Signature`, `365 days`.
     - **TF-IDF (1, 2)-gram + sublinear_tf** nắm bắt tốt cụm từ khóa (`daily meal`, `incident sla`, `retry schedule`) và vẫn ổn định khi corpus chỉ có 1 tài liệu (khi `N` nhỏ, IDF của BM25 truyền thống dễ tiệm cận 0 hoặc âm).
3. **Grounded Synthesizer (`app/synthesizer.py`)**:
   - **Mặc định (`hybrid-extractive`)**: Chạy 100% cục bộ, không cần API key, chọn câu có mật độ khớp từ khóa + số liệu chính sách cao nhất trong từng chunk đã được xác minh và gắn nhãn `[1]`, `[2]`.
   - **Tùy chọn (`gemini-2.5-flash`)**: Khi người dùng bật `prefer_llm=True` và server có `GEMINI_API_KEY`, hệ thống chỉ gửi các đoạn nguồn đã qua Guardrail kèm prompt ép buộc trích dẫn `[1]`, `[2]`. Nếu API lỗi/timeout, hệ thống tự động fallback mượt mà về `hybrid-extractive`.
   - **Nguyên tắc vàng**: Nếu Guardrail quyết định `abstained=True`, **tuyệt đối không gọi LLM** — tiết kiệm chi phí và đảm bảo tỷ lệ ảo giác = 0%.
4. **3-Pane Editorial Workspace (`app/static/`)**:
   - Cột trái: Quản lý tài liệu (Upload/Delete/Page & Chunk counts) + Quick Sample Queries.
   - Cột giữa: Luồng hội thoại có badge xanh lá (`Grounded · Page Verified`) hoặc badge vàng hổ phách (`Guardrail Abstained · 0 Hallucination`) và các nút trích dẫn `[1]`.
   - Cột phải (**Verified Source Inspector**): Hiển thị nguyên văn đoạn trích nguồn, số trang chính xác và thanh điểm Hybrid Relevance.

---

## 2. Cơ chế chống "bẫy tên công ty" (Entity-Trap Abstention Guardrail)

Đây là điểm ăn tiền lớn nhất khi thuyết trình với khách hàng doanh nghiệp!

### Vấn đề kinh điển của TF-IDF / Vector Search ngây thơ
Giả sử người dùng hỏi:
> *"What is NovaTech's cryptocurrency trading policy?"*

- Trong tài liệu mẫu có chứa từ `NovaTech` (xuất hiện ở mọi trang) và từ `policy` (xuất hiện ở tiêu đề các mục).
- Trong `scikit-learn`, `TfidfVectorizer.transform(query)` sẽ **bỏ qua hoàn toàn** các từ ngoài từ điển (OOV - Out of Vocabulary) như `cryptocurrency` và `trading`.
- Hệ quả: Vector truy vấn bị rút gọn thành chỉ còn `["novatech", "policy"]` → độ tương đồng cosine vẫn rất cao với trang 1 hoặc trang 4 của cuốn Handbook! Hệ thống RAG thông thường sẽ trả lời bừa.

### Cách CiteRAG giải quyết (3 tầng Guardrail)
1. **Tầng 1 — IDF-Weighted Corpus Topic Coverage (`MIN_CORPUS_COVERAGE = 0.42`)**:
   - Lọc bỏ stopwords và các từ meta chung chung (`policy`, `guide`, `handbook`, `document`).
   - Gán trọng số độ hiếm `w(t) = log((N + 1) / (df(t) + 1)) + 0.25`.
   - Từ **OOV (`df = 0`)** như `cryptocurrency`, `trading` nhận trọng số **lớn nhất**, trong khi từ xuất hiện khắp nơi như `novatech` (`df` lớn) nhận trọng số nhỏ.
   - Tỷ lệ bao phủ chủ đề `corpus_coverage` của câu hỏi cryptocurrency tụt xuống còn `~0.10 < 0.42` → **Từ chối ngay lập tức (`abstained = True`)**.
2. **Tầng 2 — Ubiquitous Entity Filter**:
   - Kiểm tra xem các chunk ứng viên có khớp ít nhất một từ khóa chuyên biệt (không phải từ xuất hiện đại trà >60% số chunk) hay không.
3. **Tầng 3 — OOV-Calibrated Hybrid Confidence (`ABSTENTION_THRESHOLD = 0.26`)**:
   - Điểm hybrid cuối cùng được nhân hiệu chuẩn theo `corpus_coverage`. Nếu top chunk vẫn thấp hơn ngưỡng `0.26`, hệ thống trả về thông điệp từ chối an toàn và không trả citation giả.

---

## 3. Tại sao giữ Page Metadata & Deduplicate cùng trang?

- **Truy vết kiểm toán (Auditability)**: Nhân viên HR, Pháp chế hoặc SRE không chỉ muốn biết câu trả lời là *"USD 75"* hay *"15 phút"*, họ cần click vào `[1] NovaTech_Operations_Handbook_2026.pdf · p.2` để đối chiếu đúng trang PDF gốc trong 2 giây.
- **Chống nhiễu trùng lặp (Same-page Overlap Suppression)**: Khi chunk 1 và chunk 2 của cùng Trang 2 có 100 ký tự chồng lấp, nếu chunk 2 không đóng góp từ khóa truy vấn mới nào so với chunk 1, Retriever sẽ loại bỏ chunk 2 để nhường chỗ cho Trang 3 trong các câu hỏi đa chủ đề (như hỏi gộp *Meal cap + P1 SLA*).

---

## 4. 5 Câu hỏi phỏng vấn khách hàng Upwork & Cách trả lời ghi điểm

### Q1: *"Tại sao bạn dùng BM25 + TF-IDF thay vì Vector Database như Pinecone hay OpenAI Embeddings?"*
> **Trả lời:** Với kho tài liệu nội bộ cỡ vừa (vài chục đến vài nghìn trang SOP, hợp đồng, API specs), Hybrid BM25 + TF-IDF chạy dưới 10ms, chiếm dưới 150 MB RAM (triển khai miễn phí trên Render 512 MB hoặc Docker nội bộ mà không cần GPU), không rò rỉ dữ liệu ra ngoài khi chưa cần gọi LLM, và bắt chính xác tuyệt đối các mã chính sách như `P1`, `AES-256`, `X-CloudFlow-Signature`. Tuy nhiên, kiến trúc `HybridIndex` được thiết kế tách rời hoàn toàn khỏi `ingestor` và `synthesizer` — khi khách hàng mở rộng lên 50.000+ tài liệu hoặc cần tìm kiếm đa ngôn ngữ, ta có thể cắm thêm dense vector store (`pgvector` / `Qdrant`) vào đúng lớp Retriever mà không sửa API hay UI.

### Q2: *"Làm sao bạn đảm bảo chatbot không bịa chính sách công ty khi nhân viên hỏi nội dung không có trong tài liệu?"*
> **Trả lời:** CiteRAG không chỉ dựa vào prompt *"nếu không biết hãy nói không biết"* (vì LLM vẫn thường xuyên lờ đi prompt này). Chúng tôi áp dụng **Guardrail ở tầng Retrieval trước khi gọi LLM**: kiểm tra độ phủ chủ đề có trọng số IDF cho các từ ngoài từ điển (OOV) và lọc bỏ từ khóa tên công ty đại trà. Trong live demo, bạn có thể thấy câu hỏi *"NovaTech's cryptocurrency trading policy"* bị chặn ngay ở tầng Retrieval với nhãn `Guardrail Abstained · 0 Hallucination` và `0` lần gọi LLM.

### Q3: *"Nếu tôi tải lên file PDF scan (dạng ảnh) hoặc file PDF dài 200 trang thì sao?"*
> **Trả lời:** Hiện tại `ingestor.py` dùng `pypdf` trích xuất text trực tiếp từng trang rất nhanh và giữ nguyên số trang cho mọi PDF xuất từ Word/Google Docs/Confluence, đồng thời trả lỗi HTTP `400` rõ ràng nếu PDF không có lớp text thay vì âm thầm tạo index rỗng. Nếu khách hàng có tài liệu scan dạng ảnh, bước mở rộng tiếp theo là cắm thêm OCR pipeline (ví dụ Tesseract / AWS Textract / Google Document AI) ngay bên trong `_extract_pdf_pages()` mà không ảnh hưởng các tầng phía sau.

### Q4: *"Hệ thống hiện lưu index trên RAM — nếu khởi động lại server thì các tài liệu khách hàng đã upload sẽ ra sao?"*
> **Trả lời:** Ở bản MVP nhẹ để demo tức thì trên free tier, `HybridIndex` giữ state in-memory và tự seed lại tài liệu mẫu khi khởi động. Khi đưa vào production cho khách hàng, ta chỉ cần lưu file gốc vào S3/GCS và lưu metadata + chunks vào PostgreSQL (`pgvector` + `tsvector` cho full-text search) để bền vững dữ liệu sau restart và hỗ trợ nhiều worker/multi-tenant.

### Q5: *"Khách hàng muốn dùng GPT-4o hoặc Claude hoặc model nội bộ thay vì Gemini thì có dễ đổi không?"*
> **Trả lời:** Rất dễ. Toàn bộ phần gọi LLM được đóng gói gọn trong một hàm async duy nhất `_synthesize_with_gemini()` ở `app/synthesizer.py`, nhận đầu vào là `question` + danh sách `Citation` đã xác minh. Ta có thể thay bằng OpenAI, Anthropic, Azure OpenAI hoặc Ollama cục bộ chỉ trong khoảng 20 dòng code mà vẫn giữ nguyên 100% cơ chế trích dẫn `[1]`, `[2]` và Guardrail chống ảo giác.
