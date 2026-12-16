---
base_model:
- google/gemma-4-26B-A4B-it
- google/gemma-4-E4B-it
language:
- ja
- en
- vi
license: apache-2.0
tags:
- gguf
- gemma4
- manga
- translation
- jvr
- jvr-7
- jvr-7-lite
---

# JVR 7 — Model Dịch Manga Nhật–Việt, Anh–Việt

**Ngôn ngữ:** Tiếng Việt · [English](README.en.md)

**JVR 7** hỗ trợ dịch manga/comic **Nhật → Việt** và **Anh → Việt** chạy cục bộ trong trình duyệt [Lilyzono](https://lilyzono.pages.dev/) hoặc ngoại tuyến qua `llama.cpp` ([lilyzono-rs/JVR](https://github.com/lilyzono-rs/JVR)).

Cả hai phiên bản nằm chung trong một repo — trình duyệt, `download_model.py` hoặc `llama.cpp` chỉ tải **duy nhất 1 tệp `.gguf`** bạn chọn:

| Phiên bản | Tệp GGUF | Dung lượng | RAM khuyến nghị | Điểm 160 bóng *(Nhật→Việt)* | Phù hợp |
| --- | --- | ---: | ---: | ---: | --- |
| **JVR 7 Lite** | [`gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf`](gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf) | **~4,2 GB** (`3,93 GiB`) | ≥ 8 GB | 6,06 / 10 | Trình duyệt Lilyzono, laptop / máy phổ thông |
| **JVR 7** | [`gemma-4-26B-A4B-it-UD-Q4_K_M.gguf`](gemma-4-26B-A4B-it-UD-Q4_K_M.gguf) | **~15,8 GB** (`15,78 GiB`) | ≥ 24 GB | **8,25 / 10** *(8,75 bộ mới)* | Máy mạnh, ưu tiên chất lượng cao nhất |

## Sử dụng nhanh

- **Trên web [Lilyzono](https://lilyzono.pages.dev/)**: chọn tab **JVR** → chọn **JVR 7 Lite (~4,2 GB)** hoặc **JVR 7 (~15,8 GB)** → bấm **Cài đặt JVR** / **Dịch**.
- **Mã nguồn & chạy ngoại tuyến (`llama.cpp`)**: xem [lilyzono-rs/JVR](https://github.com/lilyzono-rs/JVR), cài `llama-server` hỗ trợ `gemma4`, chạy `python jvr7/download_model.py --lite` (tải **JVR 7 Lite ~4,2 GB**) hoặc `python jvr7/download_model.py` (tải **JVR 7 ~15,8 GB**).
- **Web JSON-schema**: chạy với `enable_thinking: false` (mức `g4_fast`, ~7,41/10 với 26B và ~6,06/10 với E4B QAT trên 160 bóng Nhật→Việt); mức `8,25/10` (`8,75/10` trên 40 bóng mới) đo ở chế độ thinking ngoại tuyến `g4_think768`.

## Nguồn gốc & Giấy phép

- Cả hai tệp GGUF là trọng số gốc lượng tử hóa từ Google ([`gemma-4-26B-A4B-it`](https://huggingface.co/google/gemma-4-26B-A4B-it), [`gemma-4-E4B-it`](https://huggingface.co/google/gemma-4-E4B-it)) và Unsloth ([`26B GGUF`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF), [`E4B QAT GGUF`](https://huggingface.co/unsloth/gemma-4-E4B-it-qat-GGUF)), không phải trọng số LoRA tự huấn luyện.
- Điểm số do AI chấm mù trên bộ 160 bóng Nhật→Việt; chiều Anh→Việt đã kiểm thử ngoại tuyến, chưa chạy benchmark quy mô lớn tương đương.
- Model card gốc khai báo **Apache-2.0** (metadata nhúng trong GGUF giữ nhãn `gemma`); chi tiết xem [LICENSE-JVR-7.txt](LICENSE-JVR-7.txt), [PROVENANCE.json](PROVENANCE.json) và [SHA256SUMS.txt](SHA256SUMS.txt).
