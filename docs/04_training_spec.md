# Đặc tả Kiến trúc, Huấn luyện và Cơ sở Lý thuyết — Mini-GPT Tiếng Việt (Thành viên B)

> **Phạm vi tài liệu:** Đặc tả kỹ thuật của **Thành viên B (Model & Training Lead)** cho kho mã nguồn `ueTBT/mini-gpt-vi`, tuân thủ yêu cầu Đề tài 9 môn Học sâu và quy tắc bất biến **Zero-Fabrication** (không tự bịa dữ liệu, không tự bịa số đo GPU trước khi thực nghiệm trên Kaggle).

---

## 1. Kiến trúc Mini-GPT Tự Cài đặt & Hợp đồng Giao diện Liên Thành viên

### 1.1. Phân tách phần Tự cài đặt và Thư viện nền tảng

Nhằm đáp ứng yêu cầu chấm điểm kỹ thuật của đồ án (*nêu rõ phần nào nhóm tự cài đặt từ đầu*), toàn bộ kiến trúc mô hình trong [`src/models/gpt.py`](../src/models/gpt.py) được xây dựng **tự cài đặt hoàn toàn** chỉ dựa trên các tầng nguyên thủy của PyTorch (`nn.Embedding`, `nn.Linear`, `nn.LayerNorm`, `nn.Dropout`, `nn.GELU`, `nn.ModuleList`, `F.softmax`, `F.cross_entropy`), **không dùng** `nn.Transformer`, `nn.MultiheadAttention` hay các mô hình nạp sẵn từ `transformers`. Toàn bộ thực nghiệm chính v1 (`arch="classic"`, `use_sdpa=False`) sử dụng đường tính Causal Self-Attention viết tay với buffer mặt nạ tam giác dưới `causal_mask`; phần mở rộng v2 bổ sung thêm tùy chọn `use_sdpa=True` (`F.scaled_dot_product_attention`, tự động chuyển về công thức viết tay khi `return_attn_weights=True`) và biến thể `arch="modern"` (`RMSNorm + RoPE + SwiGLU` trong [`configs/gpt_20m_modern.yaml`](../configs/gpt_20m_modern.yaml)), đã kiểm chứng tương đương số học (`< 1e-5`).

Luồng xử lý của một thực thể `GPT(config)` gồm các khối tự cài đặt sau:

1. **Tầng biểu diễn đầu vào (`wte`, `wpe`, `drop`):**
   - Token Embedding `wte`: `nn.Embedding(vocab_size, n_embd)` ánh xạ chỉ số token $x \in \{0, \dots, V-1\}^{B \times T}$ sang không gian $\mathbb{R}^{B \times T \times d}$.
   - Learned Positional Embedding `wpe`: `nn.Embedding(block_size, n_embd)` học vector vị trí $\mathbb{R}^{T \times d}$ cho cửa sổ ngữ cảnh tối đa $T \le 256$.
   - Cộng hai biểu diễn và đi qua `drop = nn.Dropout(dropout)`.
2. **Ngăn xếp $L$ khối `TransformerBlock` theo chuẩn Pre-LayerNorm:**
   - Mỗi khối thực hiện hai nhánh phần dư (residual connections):
     $$x' = x + \text{CausalSelfAttention}(\text{LN}_1(x)), \qquad y = x' + \text{MLP}(\text{LN}_2(x'))$$
   - **`CausalSelfAttention`:** Dùng phép chiếu gộp `c_attn: d -> 3d` để tách $Q, K, V$ theo $H$ head (`head_dim = d // H`), tính điểm chú ý tỷ lệ $\frac{QK^\top}{\sqrt{d_{\text{head}}}}$, áp dụng mặt nạ nhân quả tam giác dưới cố định `causal_mask` (buffer đăng ký với `register_buffer`, shape `(1, 1, block_size, block_size)`), gán $-\infty$ tại các vị trí tương lai $j > i$, tính `F.softmax(..., dim=-1)`, `attn_dropout`, nhân với $V$, ghép head và đi qua phép chiếu đầu ra `c_proj: d -> d` + `resid_dropout`. Hỗ trợ tham số `return_attn_weights: bool = False` trả về ma trận trọng số `(B, n_head, T, T)` phục vụ trực quan hóa attention map trong mục *Analysis* của báo cáo ACL.
   - **`MLP`:** Mạng Feed-Forward hai tầng `c_fc: d -> 4d`, hàm kích hoạt `nn.GELU()`, `c_proj: 4d -> d` và `nn.Dropout(dropout)`.
3. **Chuẩn hóa cuối, Đầu ra & Weight Tying (`ln_f`, `lm_head`):**
   - Áp dụng `ln_f = nn.LayerNorm(n_embd, bias=bias)` sau khối Transformer thứ $L$.
   - Chiếu ra logits từ vựng bằng `lm_head = nn.Linear(n_embd, vocab_size, bias=False)`.
   - **Weight Tying:** Gắn chung con trỏ bộ nhớ `self.lm_head.weight = self.wte.weight`, giúp giảm $V \cdot d$ tham số dư thừa và đồng bộ không gian biểu diễn token đầu vào/đầu ra.
4. **Khởi tạo trọng số chuẩn GPT-2 (`_init_weights`):**
   - Toàn bộ `nn.Linear` và `nn.Embedding` khởi tạo theo $\mathcal{N}(0, 0.02^2)$ (bias bằng $0$ nếu `bias=True`).
   - Toàn bộ `nn.LayerNorm` khởi tạo `weight = 1.0` (và `bias = 0.0` nếu có).
   - Các phép chiếu cộng vào nhánh residual (`c_proj` của `CausalSelfAttention` và `MLP`, được đánh dấu `self.c_proj._residual_proj = True`) được thu nhỏ độ lệch chuẩn theo $\sigma_{\text{res}} = \frac{0.02}{\sqrt{2L}}$ nhằm giữ ổn định phương sai tín hiệu qua $2L$ phép cộng residual.
   - Khi mới khởi tạo ngẫu nhiên với phân phối gần đều trên $V = 16{,}384$ token, giá trị kỳ vọng của hàm mất mát ban đầu là $\mathcal{L}_0 \approx \ln(V) = \ln(16384) \approx 9.704$.

---

### 1.2. Đặc tả API `GPTConfig` và `GPT`

#### `GPTConfig` (`@dataclass`)
| Trường | Kiểu | Giá trị mặc định | Ràng buộc & Ý nghĩa |
| :--- | :--- | :--- | :--- |
| `vocab_size` | `int` | `16384` | $> 0$; khớp bộ BPE Tokenizer của Thành viên A (`16,384` tokens). |
| `block_size` | `int` | `256` | $> 0$; độ dài ngữ cảnh tối đa (context length) của dự án. |
| `n_layer` | `int` | `8` | $> 0$; số khối `TransformerBlock` (mặc định bản chính 20M). |
| `n_head` | `int` | `6` | $> 0$; số attention head mỗi tầng. |
| `n_embd` | `int` | `384` | $> 0$ và bắt buộc `n_embd % n_head == 0`. |
| `dropout` | `float` | `0.1` | Nằm trong đoạn `[0.0, 1.0]`. |
| `bias` | `bool` | `False` | Tắt bias cho `Linear` và `LayerNorm` theo chuẩn hiện đại gọn nhẹ. |
| `norm_style` | `str` | `"pre"` | `"pre"` (mặc định) hoặc `"post"` — cờ tùy chọn phục vụ Micro-Ablation kiến trúc trên `GPT-3M`. |
| `tie_weights` | `bool` | `True` | Chia sẻ trọng số `wte` và `lm_head` (có thể tắt ở Micro-Ablation). |
| `scale_residual_init` | `bool` | `True` | Thu nhỏ std khởi tạo lớp chiếu residual theo $0.02/\sqrt{2L}$ (có thể tắt ở Micro-Ablation). |

- `GPTConfig.from_yaml(path: str | Path) -> GPTConfig`: Đọc file YAML phẳng hoặc lồng dưới khóa `model:`, tự động lọc bỏ các khóa metadata (`model_name`, `scaling_point`, `is_main_model`, `description`) trước khi khởi tạo.
- `cfg.to_dict() -> dict[str, Any]`: Xuất dictionary thuần để nhúng vào checkpoint và log thí nghiệm.

#### Các phương thức chính của `GPT(nn.Module)`
1. **`forward(idx, targets=None, return_attn_weights=False, past_key_values=None, use_cache=False)`**
   - **Đầu vào:** `idx` kiểu `torch.LongTensor` shape `(B, T)` với $T \ge 1$ và $\text{past\_len} + T \le \text{block\_size}$; `targets` tùy chọn cùng shape `(B, T)`; `past_key_values` tùy chọn gồm `n_layer` bộ đệm `(k, v)`.
   - **Tính Loss & Hợp đồng SFT với Thành viên A:** Khi `targets is not None`, hàm tính:
     ```python
     loss = F.cross_entropy(
         logits.view(-1, logits.size(-1)),
         targets.view(-1),
         ignore_index=-100,
     )
     ```
     Nhờ `ignore_index=-100`, module [`src/train/sft.py`](../src/train/sft.py) của Thành viên A có thể gán nhãn `-100` cho toàn bộ chuỗi prompt `<|user|>...<|assistant|>` và chỉ tính gradient trên phần câu trả lời mà không cần sửa `src/models/gpt.py`.
   - **Đầu ra:** Mặc định trả về `(logits, loss)` (với `logits` shape `(B, T, vocab_size)`, `loss` là scalar tensor hoặc `None` nếu `targets is None`). Khi bật `return_attn_weights=True` và/hoặc `use_cache=True`, trả về thêm `attn_weights_list` (`n_layer` tensor `(B, n_head, T, T_kv)`) và/hoặc `present_key_values`.

2. **`count_parameters(non_embedding: bool = False) -> int`**
   - Duyệt toàn bộ `self.parameters()` và khử trùng lặp qua `param.data_ptr()` để đảm bảo nhóm trọng số chia sẻ (`wte.weight` và `lm_head.weight`) **chỉ được đếm đúng 1 lần**.
   - Nếu `non_embedding=True`, trừ đi `self.wpe.weight.numel()` theo quy ước của nanoGPT (giữ lại `wte` vì ma trận này đồng thời là lớp chiếu `lm_head`).

3. **`generate(idx, max_new_tokens, temperature=1.0, top_k=None, top_p=None, eos_token_id=None, use_cache=True)`**
   - Được gắn `@torch.no_grad()`, tự động lưu trạng thái `self.training`, chuyển sang `eval()` trong lúc sinh và khôi phục lại trạng thái ban đầu trong khối `finally`.
   - **Quy tắc tương đương KV-Cache + Learned Positional Embedding:** Khi tổng độ dài hiện tại `<= block_size`, phương thức dùng `past_key_values` (prefill một lần rồi truyền từng token cuối `(B, 1)`) để giảm chi phí xuống $\mathcal{O}(T)$ mỗi bước; ngay khi vượt quá `block_size`, bộ đệm được đặt lại để chuyển sang cửa sổ trượt `out[:, -block_size:]` nhằm giữ kết quả **khớp toán học 100%** với chế độ `use_cache=False`.
   - Hỗ trợ đầy đủ các chiến lược suy luận cho Lưới Sampling Tuần 5 và Demo Gradio Tuần 6:
     - **Greedy decoding** khi `temperature <= 0.0` (chọn `argmax`, không chia cho $0$).
     - **Temperature scaling** chia logits cho `temperature`.
     - **Top-$k$ sampling** giữ `min(top_k, V)` token có logit cao nhất.
     - **Nucleus Top-$p$ sampling** (Holtzman et al., 2020) cho $p \in (0.0, 1.0]$ (bỏ qua lọc khi `top_p == 1.0` và luôn giữ tối thiểu token có xác suất cao nhất).
     - **Dừng sớm (`eos_token_id`):** Theo dõi từng mẫu trong batch và thoát vòng lặp khi mọi chuỗi đều sinh ra token kết thúc.

4. **`predict_next_token_probs(idx, temperature=1.0, top_k=None, top_p=None, top_n=10)`**
   - Được gắn `@torch.no_grad()`, giữ nguyên `self.training`, cắt ngữ cảnh về tối đa `block_size` token cuối và trả về `(top_probs, top_indices)` sắp xếp giảm dần theo xác suất sau khi áp dụng cùng bộ lọc sampling như `generate()`, phục vụ Tab trực quan hóa phân phối xác suất token tiếp theo trong Demo Gradio.

---

### 1.3. Hợp đồng Checkpoint (Unwrapped DDP) cho Thành viên A và C

Khi huấn luyện đa GPU trên Kaggle `T4 x2` bằng `DistributedDataParallel` (hoặc biên dịch bằng `torch.compile`), các khóa trong `state_dict()` có thể mang tiền tố `module.` hoặc `_orig_mod.`. Pipeline `src/train/train_lm.py` **bắt buộc phải gỡ sạch vỏ bọc** (`raw_model = model.module if hasattr(model, "module") else model`, và xử lý `_orig_mod` nếu có) trước khi ghi đĩa, sao cho Thành viên A và Thành viên C nạp trực tiếp được trên cả CPU lẫn 1 GPU mà không cần xử lý chuỗi khóa.

Cấu trúc dictionary chuẩn cho `ckpt_latest.pt` và `ckpt_best.pt`:

```python
checkpoint = {
    "config": config.to_dict(),            # dict các siêu tham số GPTConfig
    "model_state_dict": raw_model.state_dict(),  # KHÔNG chứa tiền tố 'module.' hay '_orig_mod.'
    "optimizer_state_dict": optimizer.state_dict(),
    "scheduler_state_dict": scheduler_state,
    "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
    "step": global_step,                   # số optimizer step đã cập nhật
    "tokens_seen": tokens_seen,            # tổng số token đã huấn luyện (dùng cho Scaling Law)
    "train_loss": float(train_loss),
    "val_loss": float(val_loss),
    "git_commit": git_commit_short_sha,    # đối chiếu với docs/06_experiment_log.csv
}
```

**Mẫu code nạp chuẩn cho Thành viên A (`sft.py`) và Thành viên C (`ppl.py`):**

```python
import torch
from src.models.gpt import GPT, GPTConfig

ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
cfg = GPTConfig(**ckpt["config"])
model = GPT(cfg)
model.load_state_dict(ckpt["model_state_dict"])
model.eval()
```

### 1.4. Hợp đồng Đánh giá & Prompt Cố định với Thành viên C

1. **Tính công bằng dữ liệu & tokenizer:** Cả `KneserNeyNGramLM` ([`src/models/ngram_lm.py`](../src/models/ngram_lm.py), [`src/eval/eval_ngram.py`](../src/eval/eval_ngram.py)), `LSTMLM` ([`src/models/lstm_lm.py`](../src/models/lstm_lm.py), [`src/train/train_lstm.py`](../src/train/train_lstm.py)) và `Mini-GPT` (Thành viên B) bắt buộc đọc chung duy nhất bộ dữ liệu `mini-gpt-vi-data` (`train.bin`, `val.bin`, `test.bin` mã hóa `dtype="<u2"`, `tokenizer.json` vocab $16{,}384$, tùy chọn `meta.json`) do Thành viên A đóng băng trên Kaggle Dataset.
2. **Đơn vị hàm mất mát, BPC & `meta.json` (`src/eval/metrics.py`):**
   - `GPT.forward` trả về `val_loss` là Negative Log-Likelihood (NLL) trung bình theo **logarit tự nhiên (cơ số $e$, đơn vị nats/token)**.
   - Thành viên C truyền trực tiếp giá trị này vào `compute_ppl(avg_nll)` ($\text{PPL} = \exp(\text{avg\_nll})$) và `compute_bpc(total_nll_nats, total_chars)` ($\text{BPC} = \frac{\text{total\_nll\_nats} / \ln 2}{\text{total\_chars}}$). Số ký tự test chuẩn ưu tiên lấy từ `meta["splits"]["test"]["num_nfc_chars"]` trong `meta.json` (hoặc giải mã `tokenizer.decode(..., skip_special_tokens=True)`).
3. **Bộ 50 prompt cố định & Sinh văn bản đánh giá (`src/eval/eval_prompts.json`, `src/eval/generate_eval.py`):**
   - Chứa đúng 50 prompt tiếng Việt cố định thuộc 5 nhóm (`id` $1 \dots 50$): `continuation` (1–10), `qa` (11–20), `explanation` (21–30), `writing` (31–40), `summarization_reasoning` (41–50), với `END_OF_TEXT_ID = 1`.
   - Ở Tuần 5, `src/train/sample_grid.py` của B sinh văn bản trên đúng 50 prompt này theo seed cố định và xuất file JSON/CSV (vào thư mục `results/` hoặc `outputs/` được `.gitignore` bỏ qua) tương thích trực tiếp với `evaluate_generated_texts(texts)` và cấu trúc `human_eval_sheet.csv` của Thành viên C.

---

## 2. Bảng 5 Cấu hình Scaling Law (`3M, 6M, 10M, 20M, 27M`)

### 2.1. Công thức Đếm Tham số Lý thuyết

Với kích thước từ điển $V = 16{,}384$, độ dài ngữ cảnh $T = 256$, số tầng $L = \text{n\_layer}$, số chiều ẩn $d = \text{n\_embd}$, chế độ tắt bias (`bias = False`) và **Weight Tying** (`lm_head.weight = wte.weight`), tổng số tham số duy nhất $N_{\text{total}}$ được tính chính xác như sau:

- **Token Embedding (`wte`) kiêm `lm_head`:** $N_{\text{wte}} = V \cdot d$
- **Positional Embedding (`wpe`):** $N_{\text{wpe}} = T \cdot d$
- **Mỗi khối `TransformerBlock` (với `bias = False`):**
  - `ln_1` (`LayerNorm` chỉ có `weight`): $d$
  - `CausalSelfAttention`: `c_attn` ($d \times 3d = 3d^2$) + `c_proj` ($d \times d = d^2$) $\Rightarrow 4d^2$
  - `ln_2` (`LayerNorm` chỉ có `weight`): $d$
  - `MLP`: `c_fc` ($d \times 4d = 4d^2$) + `c_proj` ($4d \times d = 4d^2$) $\Rightarrow 8d^2$
  - Tổng một khối: $12 d^2 + 2 d$
- **LayerNorm cuối (`ln_f`):** $d$

Tổng số tham số duy nhất và các biến thể quy ước báo cáo:
$$N_{\text{total}} = V \cdot d + T \cdot d + L \cdot (12 d^2 + 2 d) + d$$
$$N_{\text{non-wpe}} = N_{\text{total}} - T \cdot d = V \cdot d + L \cdot (12 d^2 + 2 d) + d$$
$$N_{\text{backbone}} = L \cdot (12 d^2 + 2 d) + d$$

### 2.2. Bảng Thông số Kỹ thuật và Kết quả Benchmark Phần cứng (Kaggle Tesla T4)

Toàn bộ số đếm tham số dưới đây khớp chính xác từng đơn vị với `GPT.count_parameters()` từ [`src/models/gpt.py`](../src/models/gpt.py). Các cột thông lượng và VRAM là **số đo thực tế** từ cell `SYNTHETIC_SPEED_BENCHMARK` của [`notebooks/kaggle_runner.ipynb`](../notebooks/kaggle_runner.ipynb) trên **1× NVIDIA Tesla T4 (`FP16 AMP`, `batch_size=16`, `block_size=256`, `warmup=5`, `timed=20`)**, với cơ sở dự toán 1 epoch dựa trên tập `train.bin` thật của Thành viên A (**`220,188,513` tokens**, `419.98 MB`).

| Mốc | File YAML | $L$ | $H$ | $d$ | $d_{\text{head}}$ | Tham số Backbone ($L$ blocks + `ln_f`) | Tham số Non-WPE (`count_parameters(True)`) | Tổng tham số duy nhất $N_{\text{total}}$ | Thời gian/step (ms) | Tokens/giây (1× T4 FP16) | Peak VRAM (MB) | Dự toán 1 epoch (giờ, 1× T4) |
| :--- | :--- | :---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **3M** | `configs/gpt_3m.yaml` | 4 | 4 | 128 | 32 | 787,584 | 2,884,736 | **2,917,504** | 24.66 | 166,065.3 | 1,018.2 | 0.368 |
| **6M** | `configs/gpt_6m.yaml` | 6 | 6 | 192 | 32 | 2,656,704 | 5,802,432 | **5,851,584** | 40.31 | 101,617.7 | 1,294.8 | 0.602 |
| **10M** | `configs/gpt_10m.yaml` | 8 | 8 | 256 | 32 | 6,295,808 | 10,490,112 | **10,555,648** | 63.42 | 64,582.5 | 1,687.1 | 0.947 |
| **20M (Chính)** | `configs/gpt_20m.yaml` | 8 | 6 | 384 | 64 | 14,162,304 | 20,453,760 | **20,552,064** | 76.68 | 53,414.9 | 1,875.8 | 1.145 |
| **27M** | `configs/gpt_27m.yaml` | 12 | 6 | 384 | 64 | 21,243,264 | 27,534,720 | **27,633,024** | 106.39 | 38,498.9 | 2,370.1 | 1.589 |

> **Cấu hình Scaling Law mở rộng (đã đo thật trong Cell `6D` trên `2× T4 DDP FP16 AMP`, `65,536 tokens/step`):**
> - `configs/gpt_1_3m.yaml` (`L=4, H=2, d=64`, $N_{\text{bb}} = 197{,}184$, $N_{\text{non-wpe}} = 1{,}245{,}760$, $N_{\text{total}} = 1{,}262{,}144$): `B=32×GA=4`, `492,046.6 tok/s`, Peak VRAM `1,776.0 MB`, 1 epoch (`3,360` steps) = `483.85s` (`0.134h`).
> - `configs/gpt_14m.yaml` (`L=12, H=8, d=256`, $N_{\text{bb}} = 9{,}443{,}584$, $N_{\text{non-wpe}} = 13{,}637{,}888$, $N_{\text{total}} = 13{,}703{,}424$): `B=32×GA=4`, `95,237.1 tok/s`, Peak VRAM `4,117.1 MB`, 1 epoch (`3,360` steps) = `2,409.09s` (`0.669h`).
> - `configs/gpt_46m.yaml` (`L=12, H=8, d=512`, $N_{\text{bb}} = 37{,}761{,}536$, $N_{\text{non-wpe}} = 46{,}150{,}144$, $N_{\text{total}} = 46{,}281{,}216$): `B=16×GA=8`, `53,731.4 tok/s`, Peak VRAM `3,383.3 MB`, 1 epoch (`3,360` steps) = `4,256.92s` (`1.183h`).
> - Đối chứng `configs/gpt_27m.yaml` (`2 epochs`, `6,720` steps, `B=32×GA=4`): `77,406.0 tok/s`, Peak VRAM `4,559.5 MB`, tổng thời gian = `5,831.17s` (`1.620h`).

> **Nhận xét phần cứng thực tế:** Ngay cả cấu hình lớn nhất `27M` ở `B=16, T=256` cũng chỉ tiêu thụ `2,370.1 MB` VRAM (~15.8% dung lượng 15 GB của Tesla T4), còn rất nhiều dư địa để nâng `batch_size=32` khi huấn luyện thực tế trên cụm `T4 x2` DDP. Tổng thời gian dự toán 1 epoch (220.19M tokens) cho cả 5 cấu hình trên 1× T4 ở `B=16` chỉ khoảng `4.651` giờ (và nhanh hơn đáng kể khi chạy `T4 x2` DDP ở `B=32`), hoàn toàn phù hợp ngân sách GPU 30 giờ/tuần của Kaggle.

> **Quy chuẩn thực nghiệm Scaling Law (Tuần 4):** Khi khớp hàm $L(N) = a \cdot N^{-\alpha} + c$ trong `src/analysis/scaling_fit.py` của Thành viên C, cả 5 mô hình (`3M..27M`) bắt buộc phải huấn luyện cùng một tổng ngân sách token (`tokens_seen` bằng nhau) trên cùng tập `train.bin` / `val.bin` và đánh giá `test_loss` trên cùng tập `test.bin`.

---

## 3. Đặc tả Cấu hình Pre-training (Tuần 2–4)

### 3.1. Cổng Dữ liệu & Nạp Token bằng `np.memmap`

- Nguồn dữ liệu bắt buộc từ Kaggle Dataset `nxb1102/mini-gpt-vi-data` của Thành viên A (mount tại `/kaggle/input/datasets/nxb1102/mini-gpt-vi-data/` hoặc `/kaggle/input/mini-gpt-vi-data/`): `train.bin` (`220,188,513` tokens, `419.98 MB`), `val.bin` (`12,244,888` tokens, `23.36 MB`), `test.bin` (`12,023,780` tokens, `22.93 MB`, mã hóa `np.uint16` / `dtype="<u2"`), `tokenizer.json` ($V = 16{,}384$) và `meta.json` (chứa `splits.<split>.num_nfc_chars` phục vụ tính BPC thống nhất toàn nhóm).
- Pipeline `src/train/train_lm.py` đọc file `.bin` bằng `np.memmap(..., dtype="<u2", mode="r")` để truy cập lát cắt ngẫu nhiên dài $T + 1 = 257$ token (`x = seq[:-1]`, `y = seq[1:]`) với mức tiêu thụ RAM gần bằng $0$.
- Nếu thiếu bất kỳ file nào trong 4 file bắt buộc (`train.bin`, `val.bin`, `test.bin`, `tokenizer.json`), `train_lm.py` ném `FileNotFoundError` ngay lập tức (không bao giờ tự sinh file giả).

### 3.2. Độ chính xác hỗn hợp (`torch.amp` FP16 + `GradScaler`)

GPU NVIDIA Tesla T4 (kiến trúc Turing, SM 7.5) tăng tốc mạnh phép nhân ma trận qua **Tensor Core FP16** (không hỗ trợ native `bfloat16` như Ampere). Do đó huấn luyện sử dụng cấu hình chuẩn:

- Forward & loss chạy trong ngữ cảnh `torch.amp.autocast("cuda", dtype=torch.float16)`.
- Sử dụng `GradScaler` để tránh underflow gradient trong miền FP16:
  1. Nhân loss theo tỷ lệ tích lũy gradient: `scaler.scale(loss / grad_accum_steps).backward()`.
  2. Sau khi tích lũy đủ `grad_accum_steps` micro-batch, gọi `scaler.unscale_(optimizer)` rồi cắt chuẩn gradient `torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)`.
  3. Gọi `scaler.step(optimizer)` và `scaler.update()`, sau đó `optimizer.zero_grad(set_to_none=True)`.

### 3.3. Bộ tối ưu `AdamW`, Lịch trình Learning Rate & Gradient Accumulation

- **Optimizer `AdamW`:**
  - $\beta_1 = 0.9$, $\beta_2 = 0.95$, $\epsilon = 10^{-8}$.
  - **Weight Decay có chọn lọc (`weight_decay = 0.1`):** Chỉ áp dụng cho các tham số $\ge 2\text{D}$ (ma trận trọng số `Linear` và `Embedding`); đặt `weight_decay = 0.0` cho các tham số 1D (`LayerNorm.weight`, bias nếu bật).
- **Lịch trình Learning Rate (Linear Warmup + Cosine Decay):**
  - **Linear Warmup:** Tăng tuyến tính từ $\approx 0$ lên $\eta_{\max}$ trong $W$ bước đầu (khoảng $2\%\text{--}5\%$ tổng số optimizer step, tối thiểu 100–200 bước) để ổn định thống kê bậc 2 của AdamW khi khởi tạo.
  - **Cosine Decay:** Giảm mịn theo nửa chu kỳ cosin từ $\eta_{\max}$ xuống $\eta_{\min} = 0.1\,\eta_{\max}$ tại `max_steps`:
    $$\eta(t) = \eta_{\min} + \frac{1}{2}(\eta_{\max} - \eta_{\min})\left(1 + \cos\!\left(\pi \frac{t - W}{T_{\max} - W}\right)\right)$$
  - Learning rate tối ưu (ví dụ khảo sát $\eta_{\max} \in \{3\times 10^{-4}, 6\times 10^{-4}, 1\times 10^{-3}\}$) sẽ được kiểm chứng và chốt trên chạy thử nghiệm `GPT-3M` ở Tuần 2.
- **Gradient Accumulation (~65k tokens / optimizer step):**
  - Với `block_size = 256`, kích thước batch hiệu dụng mục tiêu là:
    $$\text{Tokens/step} = B_{\text{micro}} \times T \times K_{\text{accum}} \times N_{\text{GPU}} \approx 65{,}536\text{ tokens} \quad (= 256 \times 256)$$
  - Cấu hình tham chiếu:
    - **1 GPU T4:** `batch_size = 32`, `grad_accum_steps = 8` $\Rightarrow 32 \times 256 \times 8 = 65{,}536$ tokens/step.
    - **2 GPU T4 x2 (DDP):** `batch_size = 32`, `grad_accum_steps = 4`, `world_size = 2` $\Rightarrow 32 \times 256 \times 4 \times 2 = 65{,}536$ tokens/step.

### 3.4. Huấn luyện Đa GPU (`T4 x2` DDP) qua `torchrun`

- Khởi chạy trên Kaggle `T4 x2` bằng:
  ```bash
  torchrun --standalone --nproc_per_node=2 -m src.train.train_lm \
      --config configs/gpt_20m.yaml \
      --data_dir /kaggle/input/mini-gpt-vi-data \
      --out_dir /kaggle/working/checkpoints/gpt_20m_main \
      --log_dir /kaggle/working/outputs/logs/gpt_20m_main \
      --batch_size 32 --grad_accum_steps 4 --max_steps 6720 --lr 6e-4 --amp
  ```
- Khởi tạo nhóm tiến trình backend `nccl`, gán thiết bị theo `LOCAL_RANK`, bọc mô hình bằng `DistributedDataParallel(model, device_ids=[local_rank])`.
- Dùng `with model.no_sync():` cho $K_{\text{accum}} - 1$ micro-step đầu tiên và chỉ đồng bộ All-Reduce ở micro-step cuối cùng của mỗi optimizer step, giảm đáng kể nghẽn giao tiếp PCIe giữa 2 GPU T4.
- Trong pha validation, các rank tính tổng loss cục bộ rồi gộp bằng `dist.all_reduce` để báo cáo `val_loss` chính xác trên toàn tập kiểm định; chỉ `rank == 0` ghi checkpoint, log CSV/TensorBoard/W&B và đồng bộ Hugging Face Hub.

### 3.5. Quản lý Bộ nhớ `/kaggle/working/` (< 20 GB), Lưu/Resume & Logging

1. **Giới hạn 20 GB ổ đĩa Kaggle:**
   - Tuyệt đối không lưu checkpoint theo từng mốc `ckpt_step_XXXX.pt` tràn ổ đĩa trong lúc chạy ngầm 12 giờ.
   - Chỉ duy trì tối đa **2 tệp** cho mỗi run:
     - `ckpt_latest.pt`: Ghi đè **nguyên tử** (ghi vào `ckpt_latest.pt.tmp` trước rồi `os.replace`) để tránh hỏng tệp nếu Kaggle ngắt phiên đột ngột đúng lúc đang ghi.
     - `ckpt_best.pt`: Chỉ cập nhật khi `val_loss` mới thấp hơn kỷ lục trước đó.
   - Tùy chọn sao lưu `ckpt_best.pt` và `ckpt_latest.pt` lên Hugging Face Hub bằng `HF_TOKEN` sau mỗi chu kỳ đánh giá (được tích hợp trong `notebooks/kaggle_runner.ipynb`).
2. **Cơ chế Resume chính xác (`--resume`):**
   - Khôi phục đồng thời `model_state_dict`, `optimizer_state_dict`, `scheduler_state_dict`, `scaler_state_dict`, `step`, `tokens_seen`, `best_val_loss` và trạng thái RNG (`torch`, `cuda`, `numpy`, `random`) để đồ thị loss tiếp nối liên tục sau giới hạn phiên 12h của Kaggle.
3. **Ghi nhận Log & Truy vết (`TensorBoard` / `W&B` / `06_experiment_log.csv`):**
   - Mọi lượt chạy ghi `train_metrics.csv` cục bộ tại `/kaggle/working/outputs/` và event files cho **TensorBoard** (`SummaryWriter`) + tùy chọn **Weights & Biases** (`WANDB_API_KEY` trong Kaggle Secrets) để chia sẻ minh bạch cho giảng viên.
   - Các cột chuẩn đối chiếu vào bảng tổng hợp `06_experiment_log.csv` của Thành viên C: `run_id`, `model_config`, `n_params`, `git_commit`, `step`, `tokens_seen`, `train_loss`, `val_loss`, `val_ppl`, `lr`, `hardware`, `notes`.

---

## 4. Tóm tắt Học thuật Hai Bài báo Nền tảng (Tuần 1)

### 4.1. Bài báo 1: Vaswani et al. (2017) — *Attention Is All You Need*

**Thông tin thư mục:** Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Łukasz Kaiser, và Illia Polosukhin (2017). *Attention Is All You Need*. Advances in Neural Information Processing Systems 30 (NeurIPS 2017), trang 5998–6008.

#### Bối cảnh và Động lực
Trước năm 2017, các mô hình xử lý chuỗi dẫn đầu trong dịch máy và mô hình hóa ngôn ngữ đều dựa vào mạng hồi quy (RNN, LSTM, GRU) hoặc mạng tích chập (ConvS2S, ByteNet). Nhược điểm cố hữu của RNN/LSTM là tính tuần tự theo bước thời gian: trạng thái ẩn $h_t$ phụ thuộc trực tiếp vào $h_{t-1}$, ngăn cản việc song song hóa tính toán trong mỗi mẫu huấn luyện và khiến đường đi thông tin giữa hai vị trí cách nhau $n$ token có độ dài $\mathcal{O}(n)$, làm suy giảm khả năng nắm bắt phụ thuộc xa (long-range dependencies). Vaswani et al. (2017) đề xuất kiến trúc **Transformer**, loại bỏ hoàn toàn cấu trúc hồi quy và tích chập, chỉ dựa vào cơ chế tự chú ý (**Self-Attention**) để kết nối trực tiếp mọi cặp vị trí trong chuỗi với độ dài đường đi hằng số $\mathcal{O}(1)$ và khả năng song song hóa tối đa trên GPU.

#### Kiến trúc và Cơ chế Cốt lõi
1. **Encoder–Decoder nguyên bản & Biểu diễn vị trí (Positional Encoding):**
   Transformer gốc gồm nhánh Encoder ($N=6$ tầng) và nhánh Decoder ($N=6$ tầng). Vì Self-Attention có tính bất biến hoán vị (permutation-equivariant), mô hình phải bổ sung thông tin thứ tự token qua vector mã hóa vị trí cộng trực tiếp vào token embedding:
   $$PE_{(pos, 2i)} = \sin\!\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right), \qquad PE_{(pos, 2i+1)} = \cos\!\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right)$$
   Nhóm tác giả cũng thử nghiệm **Learned Positional Embeddings** và quan sát được kết quả tương đương khi độ dài chuỗi cố định trong ngưỡng huấn luyện.
2. **Scaled Dot-Product Attention:**
   Với truy vấn $Q$, khóa $K$ (chiều $d_k$) và giá trị $V$ (chiều $d_v$), đầu ra được tính bởi:
   $$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$$
   Hệ số chia $\frac{1}{\sqrt{d_k}}$ đóng vai trò thiết yếu về mặt toán học: nếu các thành phần của $q, k$ độc lập có trung bình $0$ và phương sai $1$, tích vô hướng $q \cdot k$ có phương sai bằng $d_k$. Khi $d_k$ lớn, độ lớn logit tăng khiến hàm softmax rơi vào vùng bão hòa với gradient cực nhỏ; phép chia cho $\sqrt{d_k}$ đưa phương sai về $1$.
3. **Multi-Head Attention:**
   Thay vì thực hiện một phép chú ý duy nhất trên toàn bộ $d_{\text{model}}$ chiều, mô hình chiếu tuyến tính $Q, K, V$ sang $h$ không gian con chiều $d_k = d_v = d_{\text{model}} / h$, tính attention song song rồi ghép lại:
   $$\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, \dots, \text{head}_h)W^O, \qquad \text{head}_i = \text{Attention}(QW_i^Q, KW_i^K, VW_i^V)$$
   Cơ chế này cho phép mô hình đồng thời chú ý tới thông tin ở các không gian biểu diễn và khoảng cách ngữ nghĩa/cú pháp khác nhau.
4. **Causal (Masked) Self-Attention trong Decoder:**
   Để bảo toàn tính chất tự hồi quy khi dự đoán token tiếp theo, tầng self-attention trong Decoder chèn mặt nạ tam giác trên gán giá trị $-\infty$ trước bước `softmax` đối với mọi kết nối tới các vị trí tương lai ($j > i$), chặn triệt để rò rỉ thông tin tương lai.
5. **Mạng Feed-Forward theo từng vị trí, Kết nối phần dư & LayerNorm:**
   Mỗi tầng chứa mạng FFN hai lớp $\text{FFN}(x) = \max(0, xW_1 + b_1)W_2 + b_2$ (chiều trung gian $d_{ff} = 4 d_{\text{model}}$), bọc trong kết nối phần dư và chuẩn hóa lớp theo dạng Post-LayerNorm: $\text{LayerNorm}(x + \text{Sublayer}(x))$.

#### Kết quả Nổi bật & Liên hệ trực tiếp tới Mini-GPT Tiếng Việt
Trên bộ dịch máy WMT 2014 (EN–DE và EN–FR), Transformer đạt điểm BLEU kỷ lục mới ($28.4$ EN–DE, $41.8$ EN–FR) với chi phí huấn luyện FLOPs thấp hơn hàng bậc so với mô hình RNN/CNN tốt nhất thời điểm đó.

Đối với dự án **Mini-GPT Tiếng Việt (`src/models/gpt.py`)**:
- Mô hình của nhóm kế thừa nhánh **Decoder** với `CausalSelfAttention` dùng mặt nạ tam giác `causal_mask` và `Scaled Dot-Product Attention` chia $\sqrt{d_{\text{head}}}$.
- Ba tinh chỉnh thực dụng theo tiến hóa hiện đại được áp dụng so với bản 2017 gốc: (i) dùng **Learned Positional Embedding** (`wpe`) cho ngữ cảnh cố định `block_size = 256` thay vì hàm sin/cos; (ii) chuyển từ **Post-LayerNorm** sang **Pre-LayerNorm** để huấn luyện ổn định không cần warmup quá nhạy; và (iii) thay hàm kích hoạt `ReLU` trong `MLP` bằng `GELU`.

```bibtex
@inproceedings{vaswani2017attention,
  title     = {Attention Is All You Need},
  author    = {Vaswani, Ashish and Shazeer, Noam and Parmar, Niki and Uszkoreit, Jakob and Jones, Llion and Gomez, Aidan N. and Kaiser, {\L}ukasz and Polosukhin, Illia},
  booktitle = {Advances in Neural Information Processing Systems},
  volume    = {30},
  pages     = {5998--6008},
  year      = {2017},
  publisher = {Curran Associates, Inc.}
}
```

---

### 4.2. Bài báo 2: Radford et al. (2019) — *Language Models are Unsupervised Multitask Learners*

**Thông tin thư mục:** Alec Radford, Jeffrey Wu, Rewon Child, David Luan, Dario Amodei, và Ilya Sutskever (2019). *Language Models are Unsupervised Multitask Learners*. OpenAI Technical Report (GPT-2), 2019.

#### Bối cảnh và Động lực
Các hệ thống NLP truyền thống phụ thuộc mạnh vào dữ liệu gán nhãn thủ công theo từng tác vụ riêng lẻ hoặc mô hình tiền huấn luyện kết hợp tinh chỉnh có giám sát (như GPT-1 hay BERT). Radford et al. (2019) đặt giả thuyết trung tâm rằng một mô hình ngôn ngữ có đủ năng lực biểu diễn, khi được huấn luyện không giám sát trên một tập văn bản đủ lớn và đa dạng, có thể học đồng thời nhiều tác vụ ở dạng **zero-shot** mà không cần cập nhật lại tham số. Về mặt xác suất, bất kỳ tác vụ nào cũng có thể biểu diễn dưới dạng ước lượng phân phối có điều kiện $p(\text{output} \mid \text{input}, \text{task})$, và mục tiêu mô hình hóa ngôn ngữ tự hồi quy chuẩn:
$$p(x) = \prod_{i=1}^{n} p(s_i \mid s_1, s_2, \dots, s_{i-1})$$
tự nhiên hội tụ về bộ ước lượng đa nhiệm khi ngữ cảnh mở đầu (prompt) chứa chỉ dẫn ngầm định về tác vụ cần thực hiện.

#### Dữ liệu WebText, Tokenization và Những Thay đổi Kiến trúc GPT-2
1. **Tập dữ liệu WebText & Byte-level BPE:**
   Tác giả thu thập tập dữ liệu **WebText** (~40 GB văn bản từ hơn 8 triệu tài liệu) bằng cách lọc các liên kết ngoài được cộng đồng Reddit đánh giá tối thiểu 3 karma nhằm đảm bảo chất lượng ngôn ngữ tự nhiên đa miền, đồng thời loại bỏ Wikipedia để tránh chồng lấn tập đánh giá. Bộ tách từ sử dụng **Byte-level Byte Pair Encoding (BPE)** với kích thước từ vựng $50{,}257$, đảm bảo mã hóa được mọi chuỗi Unicode mà không sinh ký tự `<UNK>` (zero-OOV).
2. **Chuyển từ Post-LayerNorm sang Pre-LayerNorm:**
   So với GPT-1, GPT-2 chuyển `LayerNorm` vào **đầu vào của mỗi sub-block** (`attn(ln_1(x))`, `mlp(ln_2(x))`) và bổ sung thêm một tầng `LayerNorm` cuối cùng (`ln_f`) sau khối Transformer cuối cùng. Cách bố trí này giữ đường truyền thẳng (identity path) trong nhánh residual luôn thông suốt từ đầu đến cuối mạng, giúp gradient lan truyền ổn định hơn khi tăng số tầng $N$.
3. **Tỷ lệ Khởi tạo Phần dư $1/\sqrt{2N}$ (Residual Projection Scaling):**
   Khi cộng dồn $2N$ đầu ra của các sub-layer ($N$ lớp attention và $N$ lớp MLP) vào dòng residual, phương sai tín hiệu có xu hướng tăng tuyến tính theo độ sâu $N$. GPT-2 giải quyết triệt để vấn đề này bằng cách nhân độ lệch chuẩn khởi tạo của các ma trận chiếu đầu ra vào nhánh residual (`c_proj`) với hệ số $\frac{1}{\sqrt{2N}}$ (với $N = \text{n\_layer}$).
4. **Weight Tying & Mở rộng Quy mô (Scaling):**
   GPT-2 chia sẻ chung trọng số giữa ma trận Token Embedding đầu vào và lớp chiếu Softmax đầu ra (**Weight Tying**), đồng thời khảo sát nhất quán 4 quy mô tham số (`117M`, `345M`, `762M`, `1.5B`) với cửa sổ ngữ cảnh 1024 token. Kết quả thực nghiệm cho thấy log-perplexity và hiệu năng trên các bộ đọc hiểu, tóm tắt, dịch thuật và hỏi đáp giảm đều đặn theo quy mô tham số và dung lượng dữ liệu, dù mô hình hoàn toàn chưa chạm ngưỡng bão hòa.

#### Đóng góp Thực nghiệm & Liên hệ trực tiếp tới Mini-GPT Tiếng Việt
GPT-2 đạt kết quả zero-shot dẫn đầu trên 7/8 tập dữ liệu ngôn ngữ chuẩn (LAMBADA, WikiText-2, WikiText-103, Penn Treebank, Children's Book Test, 1BW) và chứng minh tính khả thi của **prompt-based language modeling**.

Đối với dự án **Mini-GPT Tiếng Việt**:
- **Kiến trúc chuẩn hóa:** [`src/models/gpt.py`](../src/models/gpt.py) cài đặt trung thành cả ba trụ cột kỹ thuật của GPT-2: (1) **Pre-LayerNorm + `ln_f`**, (2) **Residual Projection Scaling** $0.02 / \sqrt{2 L}$ qua cờ `_residual_proj`, và (3) **Weight Tying** (`lm_head.weight = wte.weight`) giúp tiết kiệm hơn $6.29\text{M}$ tham số ở bản chính $d=384, V=16384$.
- **Thực nghiệm Scaling Law:** Chuỗi 5 cấu hình (`3M, 6M, 10M, 20M, 27M`) phản ánh tinh thần khảo sát quy mô có kiểm soát của GPT-2 trong ngân sách GPU T4 sinh viên.
- **Đánh giá Prompt-based & SFT:** Bộ 50 prompt đa dạng trong `src/eval/eval_prompts.json` (tiếp nối câu, hỏi đáp, giải thích, viết đoạn văn, tóm tắt/suy luận) kiểm tra trực tiếp năng lực xử lý prompt sau Pre-training, làm nền đối chứng trước và sau bước Instruction-Tuning (`sft.py`) của Thành viên A.

```bibtex
@article{radford2019language,
  title   = {Language Models are Unsupervised Multitask Learners},
  author  = {Radford, Alec and Wu, Jeffrey and Child, Rewon and Luan, David and Amodei, Dario and Sutskever, Ilya},
  journal = {OpenAI Blog},
  volume  = {1},
  number  = {8},
  pages   = {9},
  year    = {2019}
}
```

---

## 5. Kết quả Thực nghiệm Thực tế trên Cụm GPU Kaggle T4 x2 (Zero-Fabrication)

Toàn bộ các số liệu dưới đây được đo đạc trực tiếp từ các phiên chạy tự động trên cụm máy ảo Kaggle kép (GPU Nvidia Tesla T4 x2, DDP backend NCCL, PyTorch 2.6.0+cu124) trên tập dữ liệu chuẩn hóa của Thành viên A (`mini-gpt-vi-data`, 16,384 từ vựng BPE, độ dài ngữ cảnh $T=256$, `batch_size = 32`, `grad_accum_steps = 4`, tương đương $65{,}536$ tokens/bước).

### 5.1. Bảng Tổng hợp So sánh Mô hình Cơ sở (Baselines) và Mini-GPT

| Mô hình | Số tham số | Tokens huấn luyện | Test Loss (nats) | Test PPL (↓) | Test BPC (↓) | Top-1 / Top-5 Acc | Thời gian chạy | Ghi chú kiến trúc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **LSTM (2 tầng)** | 12.59M | 81.92M tokens (5,000 steps) | 4.9325 | 138.73 | 1.9230 | — | 3,203 s (~53.4 min) | Baseline tuần tự, context 256, embedding 512, hidden 512 |
| **3-gram Kneser-Ney** | — | Toàn bộ tập Train | 4.0976 | 60.20 | 1.5975 | — | 885.8 s train + 157.0 s eval | Baseline thống kê 3-gram với làm mịn Kneser-Ney |
| **Mini-GPT-3M** | 2.92M | 220.2M tokens (1 epoch, 3,360 steps) | 4.3301 | 75.95 | 1.6881 | — | 732 s (~12.2 min) | 4 layers, 4 heads, d=128 (Pre-LN, Tied, Scaled) |
| **Mini-GPT-20M (Bản chính)** | **20.55M** | **440.4M tokens (2 epochs, 6,720 steps)** | **3.1789** | **24.02** | **1.2393** | **40.37% / 60.58%** | 4,463 s (~74.4 min) | 8 layers, 6 heads, d=384 (Pre-LN, Tied, Scaled) |
| **Mini-GPT-27M (Đối chứng 2ep)** | **27.63M** | **440.4M tokens (2 epochs, 6,720 steps)** | **3.1008** | **22.22** | **1.2089** | **41.38% / 61.68%** | 5,831 s (~97.2 min) | 12 layers, 6 heads, d=384; Val Loss 3.1636 (PPL 23.65) |
| **Mini-GPT-20M (Sau SFT)** | 20.55M | 3,000 steps (`vi-alpaca`) | 4.0809 | 59.20 | 1.5910 | 32.85% / 52.87% | 1× T4 | Best Val Loss 2.3438 (PPL 10.42); đo Test Wikipedia qua `--eval_only_ckpt` |

> **Nhận xét cốt lõi:**
> 1. Mô hình chính **Mini-GPT-20M** vượt trội áp đảo toàn bộ các mô hình cơ sở: giảm Test PPL từ **138.73** (LSTM) và **60.20** (3-gram) xuống chỉ còn **24.02** (tốt hơn LSTM **5.78 lần**, tốt hơn 3-gram **2.51 lần**); khi mở rộng sang **Mini-GPT-27M (2 epochs)** đạt tiếp **`Test PPL = 22.22`** (vượt LSTM **`6.24×`**, 3-gram **`2.71×`**). *(Lưu ý công bằng: LSTM huấn luyện `81.92M` token (`< 1 epoch`) trên `1× T4` do tốc độ tuần tự BPTT, ít hơn ngân sách `440.40M` token (`2 epochs`) của Mini-GPT trên `2× T4`.)*
> 2. Về chỉ số Bits-per-character (BPC), Mini-GPT-20M đạt **1.2393 BPC** (27M đạt **1.2089 BPC**), nén văn bản tiếng Việt hiệu quả hơn hẳn LSTM (1.9230 BPC) và 3-gram (1.5975 BPC).
> 3. **Kiểm chứng độc lập của Thành viên C & Đo `Top-1 / Top-5` với `95% Bootstrap CI` (`2,000` lần trên `46,967` blocks `test.bin`):** C ([`results/gpt_20m_eval.json`](../results/gpt_20m_eval.json)) xác nhận `test_loss = 3.1789`, `test_ppl = 24.02`, `test_bpc = 1.2394`; phép đo [`results/audit_item10_test_accuracy.json`](../results/audit_item10_test_accuracy.json) ghi nhận `Pre-train 20M` đạt **`Top-1 = 40.37%` (`[40.29%, 40.46%]`), `Top-5 = 60.58%` (`[60.51%, 60.66%]`)**, `PPL = 24.02` (`[23.89, 24.16]`), còn `Sau SFT` trên cùng miền Wikipedia đạt `Top-1 = 32.85%`, `Top-5 = 52.87%`, `PPL = 59.20` (`[58.85, 59.57]`).

---

### 5.2. Thực nghiệm Quy luật Tỷ lệ (Scaling Law Suite `8` mốc `1.3M – 46M` — `1 Epoch`, `220.2M` Tokens)

Khảo sát nhất quán `8` quy mô kiến trúc (nâng từ `5` mốc lên `8` mốc với dải $N_{\text{bb}}$ trải rộng `191.5×`) được huấn luyện cùng số bước ($3{,}360$ steps), cùng số token ($220{,}200{,}960$), cùng tốc độ học cực đại ($\text{lr} = 6 \times 10^{-4}$):

| Cấu hình | Số tầng / Head / Chiều | Tổng tham số ($N$) | Tham số Backbone ($N_{bb}$) | Best Val Loss | Val PPL | Test Loss | Test PPL | Test BPC | Top-1 / Top-5 Acc | Thời gian huấn luyện |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `gpt_1_3m` *(Mở rộng)* | $L=4, H=2, d=64$ | 1,262,144 | 197,184 | 4.9827 | 145.87 | 4.9190 | 136.86 | 1.9177 | 20.76% / 37.61% | 484 s (0.13 h) |
| `gpt_3m` | $L=4, H=4, d=128$ | 2,917,504 | 787,584 | 4.4061 | 81.95 | 4.3301 | 75.95 | 1.6881 | — | 732 s (0.20 h) |
| `gpt_6m` | $L=6, H=6, d=192$ | 5,851,584 | 2,656,704 | 3.9673 | 52.84 | 3.8974 | 49.27 | 1.5194 | — | 1,166 s (0.32 h) |
| `gpt_10m` | $L=8, H=8, d=256$ | 10,555,648 | 6,295,808 | 3.6651 | 39.06 | 3.5985 | 36.54 | 1.4029 | — | 1,750 s (0.49 h) |
| `gpt_14m` *(Mở rộng)* | $L=12, H=8, d=256$ | 13,703,424 | 9,443,584 | 3.5820 | 35.95 | 3.5182 | 33.72 | 1.3716 | 36.55% / 56.08% | 2,409 s (0.67 h) |
| `gpt_20m` | $L=8, H=6, d=384$ | 20,552,064 | 14,162,304 | 3.4271 | 30.79 | 3.3647 | 28.92 | 1.3118 | — | 2,068 s (0.57 h) |
| `gpt_27m` | $L=12, H=6, d=384$ | 27,633,024 | 21,243,264 | 3.3550 | 28.64 | 3.2921 | 26.90 | 1.2835 | — | 2,885 s (0.80 h) |
| `gpt_46m` *(Mở rộng)* | $L=12, H=8, d=512$ | 46,281,216 | 37,761,536 | 3.2969 | 27.03 | **3.1699** | **23.80** | **1.2358** | **40.48% / 60.75%** | 4,257 s (1.18 h) |

#### Khớp hàm Quy luật Lũy thừa & Kiểm chứng Hết Overfit khi Mở rộng `5 → 8` Mốc
- **Kết quả ban đầu trên `5` mốc (`3M..27M`, `df = 2`):** hàm 2 tham số theo $N_{bb}$ (`LOO-CV RMSE = 0.03108`) ổn định hơn hàm 3 tham số theo $N_{bb}$ ($20.82 \cdot N_{bb}^{-0.1503} + 1.6282$, `LOO-CV RMSE = 0.08464` bị overfit khi thiếu điểm đầu/cuối). Trên $N$, hàm 3 tham số (`1555.68 · N^{-0.4612} + 2.7106`, `in-RMSE = 0.00702`, `LOO-CV RMSE = 0.04474`) bắt được độ cong embedding nhưng chênh `in-RMSE` vs `LOO-CV` tới `6.4×`.
- **Kết quả chuẩn hóa trên `8` mốc (`1.3M..46M`, `df = 5`, [`results/audit_item12_scaling_fit.json`](../results/audit_item12_scaling_fit.json)):** khi có thêm `1.3M`, `14M` và `46M`, **hàm 3 tham số $L(N) = a \cdot N^{-\alpha} + c$ trên trục $N_{bb}$ hết hoàn toàn overfit và vượt trội mọi mô hình**:
  - **Theo $N_{bb}$ — 3 tham số (Tốt nhất):** $L(N_{bb}) = \mathbf{19.01 \cdot N_{bb}^{-0.1421} + 1.5629}$ (`R² = 0.99925`, `Adj-R² = 0.99895`, `in-RMSE = 0.01528`, **`LOO-CV RMSE = 0.02880`**, ngoại suy `46M` lệch chỉ `-0.0321`, $\alpha_{\text{LOO}} \in [0.1279, 0.1651]$, $c_{\text{LOO}} \in [1.278, 1.849]$).
  - **Theo $N_{bb}$ — 2 tham số:** $L(N_{bb}) = 13.89 \cdot N_{bb}^{-0.0856}$ (`R² = 0.99747`, `Adj-R² = 0.99705`, `in-RMSE = 0.02809`, `LOO-CV RMSE = 0.04505`, ngoại suy `46M = -0.0685`, $\alpha_{\text{LOO}} \in [0.0825, 0.0871]$).
  - **Theo $N_{\text{total}}$ — 3 tham số:** $L(N) = 369.51 \cdot N^{-0.3567} + 2.4698$ (`R² = 0.99895`, `Adj-R² = 0.99854`, `in-RMSE = 0.01806`, `LOO-CV RMSE = 0.06721` vs `0.11351` của 2 tham số $29.32 \cdot N^{-0.1283}$). Hằng số sàn $c = 2.4698$ (trục $N$) và $c = 1.5629$ (trục $N_{bb}$) vẫn phản ánh giới hạn hội tụ của ngân sách `1 epoch` (`220.2M` tokens).

---

### 5.3. Thực nghiệm Phân rã Kiến trúc Đa Seed (`GPT-3M`, Seeds `42, 100, 2024`, `1,500` Steps)

Nhằm tách biệt hiệu ứng kiến trúc thực sự khỏi nhiễu ngẫu nhiên, nhóm mở rộng thí nghiệm Micro-Ablation trên `GPT-3M` (`1,500` bước = `98,304,000` tokens) từ `1` seed (`42`) lên **`3` seed (`42, 100, 2024` = `12` runs trên `2× Tesla T4`)** ([`results/audit_item6_ablation_multiseed_stats.json`](../results/audit_item6_ablation_multiseed_stats.json)):

| Biến thể Thử nghiệm | Mô tả thay đổi | Số tham số | Test Loss (`mean ± std`) | Test PPL (`mean ± std`) | Test BPC (`mean ± std`) | $\Delta$ Test Loss vs Baseline *(cặp theo seed)* |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`baseline`** | Chuẩn Pre-LN, Tied Weights, Residual Init Scaling | 2,917,504 | `4.7957 ± 0.0075` | `120.99 ± 0.90` | `1.8696 ± 0.0029` | **0.0000 (Mốc chuẩn)** |
| **`postln`** | Thay Pre-LayerNorm bằng Post-LayerNorm cổ điển | 2,917,504 | `4.9750 ± 0.0027` | `144.75 ± 0.39` | `1.9395 ± 0.0011` | **`+0.1793 ± 0.0096`** *(`~18.7σ`)* |
| **`untied`** | Tách riêng ma trận `lm_head` không chia sẻ với `wte` | 5,014,656 | `4.6242 ± 0.0021` | `101.92 ± 0.21` | `1.8028 ± 0.0008` | **`-0.1715 ± 0.0054`** *(tốn +71.9% params)* |
| **`unscaled`** | Tắt hệ số thu nhỏ khởi tạo residual $1/\sqrt{2L}$ | 2,917,504 | `4.8178 ± 0.0045` | `123.69 ± 0.56` | `1.8782 ± 0.0018` | **`+0.0221 ± 0.0033`** *(`~6.7σ` — ổn định cả 3 seed)* |

#### Phân tích Cơ chế Kỹ thuật từ Thực nghiệm Đa Seed:
1. **Pre-LN vs. Post-LN:** Post-LN làm tăng chắc chắn Test Loss qua cả 3 seed ($\Delta = +0.1793 \pm 0.0096$, tương đương `~18.7× std`) và đẩy PPL từ `120.99` lên `144.75`. Lý do: Trong Post-LN, gradient lan truyền ngược phải đi qua các lớp LayerNorm bị chuẩn hóa liên tiếp, làm suy giảm tín hiệu gradient ở các tầng đầu, trong khi Pre-LN bảo toàn đường dẫn thẳng (identity shortcut path).
2. **Untied Weights vs. Tied Weights:** Untied weights giảm loss (`4.7957 → 4.6242`) nhờ thêm $16{,}384 \times 128 = 2{,}097{,}152$ tham số độc lập (`+71.9%` params trên `3M`), nhưng Tied Weights giúp tiết kiệm `~24.00 MB` FP32 trên mô hình chính `20M` và chuẩn hóa tốt hơn theo kích thước tham số.
3. **Residual Init Scaling:** Thu nhỏ độ lệch chuẩn khởi tạo theo $0.02/\sqrt{2L}$ cải thiện nhất quán ở **cả 3 seed** (`Δ = +0.0221 ± 0.0033`, tương đương **`~6.7× std`**), chứng minh chênh lệch `+0.0250` ở seed `42` trước đó là **hiệu ứng thật**, không phải nhiễu thống kê.

---

### 5.4. Tệp Dữ liệu và Biểu đồ Khoa học Xuất bản (Artifacts)

Tất cả các tệp dữ liệu gốc và biểu đồ trực quan hóa vector hóa đã được xuất bản đồng bộ trong thư mục dự án:
- **Tệp bảng số liệu CSV & JSON:**
  - [`results/week4_scaling_summary.csv`](../results/week4_scaling_summary.csv) & [`results/audit_item12_scaling_8points.csv`](../results/audit_item12_scaling_8points.csv): Cấu hình và chỉ số 5 mốc chuẩn & 8 mốc mở rộng Scaling Law (`1.3M..46M`).
  - [`results/audit_item12_scaling_fit.json`](../results/audit_item12_scaling_fit.json) & [`results/audit_item12_gpt27m_2ep_vs_20m.json`](../results/audit_item12_gpt27m_2ep_vs_20m.json): Tham số khớp 2/3 ẩn, `LOO-CV RMSE`, `95% CI` và đối chứng `GPT-27M × 2 epochs`.
  - [`results/week4_ablation_summary.csv`](../results/week4_ablation_summary.csv), [`results/audit_item6_ablation_multiseed.csv`](../results/audit_item6_ablation_multiseed.csv) & [`results/audit_item6_ablation_multiseed_stats.json`](../results/audit_item6_ablation_multiseed_stats.json): Toàn bộ `12` lượt Micro-Ablation đa seed (`42, 100, 2024`) và thống kê `mean ± std`.
  - [`results/audit_item10_test_accuracy.json`](../results/audit_item10_test_accuracy.json): `Loss`, `PPL`, `BPC`, `Top-1 / Top-5 accuracy` & `95% Bootstrap CI` trên `12.02M` tokens `test.bin` (Pre-train 20M vs Sau SFT).
  - [`results/gpt_results.json`](../results/gpt_results.json): Lịch sử huấn luyện đầy đủ 6,720 bước và đánh giá Test tập phục vụ liên kết với Thành viên C.
  - [`results/sampling_grid/sampling_grid_summary.csv`](../results/sampling_grid/sampling_grid_summary.csv) & [`sampling_grid_results.json`](../results/sampling_grid/sampling_grid_results.json): Kết quả lưới Sampling 12 cấu hình × 50 prompt trên `GPT-20M` (`600` mẫu).
  - [`results/sampling_grid/gpt_pretrain_combo_for_human_eval.json`](../results/sampling_grid/gpt_pretrain_combo_for_human_eval.json): 50 mẫu ở cấu hình tham chiếu `(T=0.8, Top-p=0.9)` theo schema tương thích `src/analysis/human_eval.py`.
  - [`results/sampling_grid/attention_analysis_summary.json`](../results/sampling_grid/attention_analysis_summary.json): Thống kê định lượng toàn bộ `8 × 6 = 48` attention head trên các câu tiếng Việt mẫu.
- **Biểu đồ đồ án khoa học (`report/figures/`):**
  - [`report/figures/scaling_law.png`](../report/figures/scaling_law.png) (và `.pdf`): Biểu đồ đường cong Power-Law 3 tham số trên 8 mốc (`1.3M..46M`) và diễn tiến PPL/BPC kèm mốc `2 epochs` (`20M`, `27M`).
  - [`report/figures/ablation_study.png`](../report/figures/ablation_study.png) (và `.pdf`): Biểu đồ cột có thanh sai số `mean ± std` (`3 seeds`) so sánh 4 biến thể phân rã kiến trúc.
  - [`report/figures/training_curves.png`](../report/figures/training_curves.png) (và `.pdf`): Biểu đồ so sánh đường cong loss giữa LSTM, Mini-GPT và mốc NLL của 3-gram.
  - [`report/figures/ppl_bpc_comparison.png`](../report/figures/ppl_bpc_comparison.png) (và `.pdf`): So sánh cột PPL và BPC trên tập Test giữa 3-gram, LSTM và Mini-GPT.
  - [`report/figures/sampling_grid.png`](../report/figures/sampling_grid.png) (và `.pdf`): Biểu đồ tách biến 3 panel ảnh hưởng của Temperature, Top-$k$, Top-$p$ và tổ hợp thực dụng lên `Distinct-1/2` và `Rep-4`.
  - [`report/figures/attention_maps.png`](../report/figures/attention_maps.png) & [`report/figures/attention_head_summary.png`](../report/figures/attention_head_summary.png) (và `.pdf`): Bản đồ nhiệt Causal Self-Attention tiếng Việt và phân tầng chuyên môn hóa các head.

---

### 5.5. Thực nghiệm Lưới Suy luận Sampling Có Kiểm soát (Tuần 5 — `GPT-20M`, 50 Prompts × 12 Cấu hình)

Thực hiện bằng [`src/train/sample_grid.py`](../src/train/sample_grid.py) trên checkpoint cuối `gpt_20m_ckpt_best.pt` (`20,552,064` tham số), sử dụng `tokenizer.json` đóng băng của Thành viên A (`V=16,384`, `eos_token_id=1`), 50 prompt cố định từ [`src/eval/eval_prompts.json`](../src/eval/eval_prompts.json), `max_new_tokens=128`, `seed=42` (reset theo `seed + prompt_id` giúp mọi cấu hình độc lập thứ tự), `use_cache=True` trên CPU (`545.9s` cho toàn bộ 600 mẫu).

| Nhóm khảo sát | Cấu hình | $T$ | Top-$k$ | Top-$p$ | Distinct-1 (↑) | Distinct-2 (↑) | Rep-4 (↓) | Avg Tokens | Tỷ lệ dừng EOS |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Greedy** | `greedy` | `0.0` | `—` | `—` | 0.0779 | 0.1402 | **0.8091** | 122.16 | 6.0% |
| **Temperature** | `temp_0.5` | `0.5` | `—` | `1.0` | 0.1896 | 0.4534 | 0.3339 | 117.24 | 18.0% |
| *(tắt $k, p$)* | `temp_0.8` | `0.8` | `—` | `1.0` | 0.2906 | 0.7304 | 0.0618 | 117.44 | 14.0% |
| | `temp_1.0` | `1.0` | `—` | `1.0` | 0.4019 | 0.8953 | 0.0050 | 116.52 | 16.0% |
| | `temp_1.2` | `1.2` | `—` | `1.0` | **0.4779** | **0.9613** | 0.0009 | 115.76 | 14.0% |
| **Top-$k$** | `topk_10` | `1.0` | `10` | `1.0` | 0.2468 | 0.6431 | 0.0924 | 103.08 | 30.0% |
| *($T=1.0$)* | `topk_40` | `1.0` | `40` | `1.0` | 0.2900 | 0.7753 | 0.0259 | 107.72 | 26.0% |
| | `topk_100` | `1.0` | `100` | `1.0` | 0.3248 | 0.8288 | 0.0204 | 105.98 | 28.0% |
| **Top-$p$** | `topp_0.8` | `1.0` | `—` | `0.8` | 0.3084 | 0.8000 | 0.0250 | 109.52 | 22.0% |
| *($T=1.0$)* | `topp_0.9` | `1.0` | `—` | `0.9` | 0.3343 | 0.8349 | 0.0208 | 109.48 | 22.0% |
| | `topp_0.95` | `1.0` | `—` | `0.95` | 0.3481 | 0.8572 | 0.0114 | 115.06 | 12.0% |
| **Tổ hợp** | `combo_t0.8_p0.9` | `0.8` | `—` | `0.9` | 0.2673 | 0.6685 | 0.1119 | 113.62 | 18.0% |

#### Phân tích Cơ chế & Đánh đổi Diversity–Repetition:
1. **Thoái hóa lặp từ ở Greedy Decoding (Holtzman et al., 2020):** Tại $T=0.0$, mô hình rơi vào vòng lặp cụm từ nặng (`Rep-4 = 0.8091`, riêng nhóm `explanation` lên tới `0.8285`), khiến `Distinct-1` chỉ còn `0.0779`. Ví dụ thực tế trên prompt `#21` (*"Giải thích ngắn gọn khái niệm học máy (Machine Learning) là gì."*), Greedy lặp vô tận cụm *"các nhà nghiên cứu đã chỉ ra rằng..."*; còn trên prompt `#11` (*"Thủ đô của Việt Nam là thành phố nào?"*), mô hình bị thiên lệch văn phong bài hành chính Wikipedia (*"Phường Tân Thành được chia thành 7 khu phố: 1, 2, 3, 4, 5, 5, 5, 6, 6, 7, 7, 7..."*).
2. **Tác động tách biến của Temperature:** Khi tăng $T$ từ `0.5` $\to$ `0.8` $\to$ `1.0`, lặp 4-gram giảm hơn 54 lần (từ `0.3339` xuống `0.0050`), trong khi `Distinct-2` tăng gấp đôi (từ `0.4534` lên `0.8953`). Tuy nhiên khi đẩy lên $T=1.2$, dù `Distinct-1 = 0.4779` cao nhất, phân phối bị làm phẳng quá mức làm mô hình lấy mẫu trúng từ hiếm lạc ngữ cảnh (VD prompt `#21` sinh *"Một con thằn lằn khan hiếm tác dụng..."*).
3. **Lọc đuôi phân phối bằng Top-$k$ và Nucleus Top-$p$:** Ở $T=1.0$, Top-$k$ cắt cứng số lượng ứng viên (với `k=40`: `Distinct-2 = 0.7753, Rep-4 = 0.0259`), còn Nucleus Top-$p$ điều chỉnh linh hoạt kích thước tập ứng viên theo entropy từng bước (`topp_0.9` đạt `Distinct-2 = 0.8349, Rep-4 = 0.0208`), giảm mạnh nguy cơ rơi vào đuôi dài vô nghĩa so với lấy mẫu $T \ge 1.0$ không lọc.
4. **Cơ sở chọn cấu hình mặc định Demo:** Tổ hợp `(T=0.8, Top-p=0.9)` (`combo_t0.8_p0.9`) đạt điểm cân bằng giữa độ mạch lạc văn phong tự nhiên (`Distinct-1 = 0.2673, Distinct-2 = 0.6685`) và kiểm soát lặp (`Rep-4 = 0.1119`), đồng thời khớp sát kết quả đánh giá độc lập của Thành viên C trên `max_new_tokens=80` (`Distinct-1 = 0.2842, Distinct-2 = 0.6553, Rep-4 = 0.1174`). Đồng thời, sự lệch hướng câu trả lời ở các prompt hỏi-đáp (`#11`, `#21`) khẳng định vai trò thiết yếu của bước Instruction-Tuning (`sft.py`) do Thành viên A đảm nhiệm.

#### Đánh giá Chống lặp Có hệ thống (50 Prompts) & Kiểm định Thống kê (Wilcoxon–Holm + Bootstrap 95% CI)
- **Kiểm định cặp trên bộ 50 prompt đóng băng (`results/{lstm,gpt,gpt_sft}_gen_eval.json`, 5,000 lần bootstrap theo prompt):**
  - `LSTM`: `Distinct-2 = 0.9442` (`[0.9291, 0.9573]`), `Rep-4 = 0.0057` (`[0.0015, 0.0122]`).
  - `Pre-train`: `Distinct-2 = 0.7704` (`[0.7209, 0.8173]`), `Rep-4 = 0.1062` (`[0.0672, 0.1512]`).
  - `Sau SFT`: `Distinct-2 = 0.7504` (`[0.6961, 0.8015]`), `Rep-4 = 0.1561` (`[0.1093, 0.2069]`).
  - Phép thử Wilcoxon–Holm 2 phía cho thấy `Pre-train` & `Sau SFT` khác `LSTM` rất có ý nghĩa ($p_{\text{Holm}} < 2 \times 10^{-6}$); còn trước khi bật phạt lặp, chênh `Rep-4` giữa `Sau SFT` và `Pre-train` chưa có ý nghĩa thống kê ($p_{\text{Holm}} = 0.168$).
- **Quét `Repetition Penalty (1.10–1.30)` & `no_repeat_ngram_size = 3` trên cả 50 prompt (`T=0.8, k=40, p=0.9, max=80, penalize_prompt=False`):**
  - **Sau SFT:** từ nền `rp=1.00, ng=0` (`corpus Distinct-2 = 0.5803`, `corpus Rep-4 = 0.2130`, `mean Rep-4 = 0.1583`), bật `rp=1.15, ng=0` giảm `corpus Rep-4` xuống `0.0603`; kết hợp **`rp=1.20, ng=3`** đạt **`corpus Distinct-1 = 0.3642`**, **`corpus Distinct-2 = 0.8020`**, **`corpus Rep-4 = 0.0271`** (giảm **7.86×**) và đưa `mean Rep-4` từng câu về **`0.0000`** ($p_{\text{Holm}} = 2.50 \times 10^{-7}$).
  - **Trước SFT:** từ `rp=1.00, ng=0` (`corpus Rep-4 = 0.0826`), bật **`rp=1.15, ng=3`** hạ `corpus Rep-4` xuống **`0.0058`** và `mean Rep-4` từng câu về **`0.0000`** ($p_{\text{Holm}} = 8.83 \times 10^{-7}$).

---

### 5.6. Trực quan hóa và Phân tích Attention Map Tiếng Việt (Tuần 5)

Sử dụng `GPT.forward(..., return_attn_weights=True)` trên 3 câu tiếng Việt đại diện (`"Trí tuệ nhân tạo đang thay đổi cách con người làm việc."`, `"Thủ đô của Việt Nam là thành phố nào?"`, `"Các bạn sinh viên tình nguyện vẫn có mặt từ sớm để hỗ trợ thí sinh."`), hệ thống tính chỉ số định lượng cho toàn bộ `8 × 6 = 48` head và phát hiện sự chuyên môn hóa rõ rệt giữa các tầng:

| Head đại diện | Vai trò chuyên môn hóa | `prev_token_score` | `long_range_score` | `bos_anchor_score` | Entropy chuẩn hóa $H$ | Diễn giải ngữ nghĩa tiếng Việt |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`L3·H1`** | **Cục bộ / Từ ghép ($t-1$)** | **0.9031** | 0.0053 | 0.1048 | 0.0783 | Gần như toàn bộ trọng số (~90.3%) dồn vào token liền trước $t-1$, giúp ghép âm tiết tiếng Việt thành từ ghép hai âm tiết (*"Tr"+"í"*, *"tuệ"*, *"nhân"+"tạo"*, *"sinh"+"viên"*, *"Thủ"+"đô"*). |
| **`L5·H5`** | **Ngữ cảnh xa ($j \le t-3$)** | 0.1714 | **0.5179** | 0.2172 | 0.7563 | Phân phối trọng số (~51.8%) về các thực từ quan trọng ở xa phía trước (VD: *"làm"* / *"việc"* chú ý ngược lại *"nhân"* / *"tạo"*; *"nào"* chú ý về *"đô"* / *"Việt"*). |
| **`L4·H5`** | **Neo đầu câu (BOS Sink)** | 0.0893 | 0.0644 | **0.8707** | 0.2109 | Tập trung ~87.1% trọng số vào vị trí đầu câu $j=0$ (hiện tượng *Attention Sink* ở các tầng giữa–sâu giúp điều tiết khối lượng xác suất dư thừa khi chưa cần truy xuất từ khóa quá khứ). |

Biểu đồ chi tiết được lưu ở định dạng vector `.pdf` và ảnh `.png` 300 DPI tại [`report/figures/attention_maps.png`](../report/figures/attention_maps.png) và [`report/figures/attention_head_summary.png`](../report/figures/attention_head_summary.png).

---

## 6. Ứng dụng Demo Gradio 3 Tab (`app.py`, Tuần 6)

Ứng dụng [`app.py`](../app.py) (`DemoEngine`, `build_demo`) cung cấp giao diện trực quan hóa tương tác đầy đủ cho phần thuyết trình và kiểm thử trên `gradio>=4.0.0` (đã xác minh chạy trên `gradio 6.33.0`):

1. **Tab 1 — Sinh văn bản & So sánh Trước / Sau SFT:** Cho phép chọn nhanh từ 50 prompt chuẩn trong [`src/eval/eval_prompts.json`](../src/eval/eval_prompts.json), xem trực tiếp phân tách mảnh subword và số token so với `block_size=256` qua **BPE Token Inspector** (kèm xem trước chuỗi đã bọc `<|user|>...<|assistant|>`), nút **Đổi seed ngẫu nhiên**, hai nút chuyển nhanh **`Chuyển câu này sang Tab 2 soi xác suất`** và **`Chuyển sang Tab 3 soi Attention`**, chạy riêng lẻ hoặc so sánh song song *Trước SFT (Pre-train 20M)* và *Sau SFT (Instruction-tuned)* theo cùng `seed`. Hỗ trợ **Auto-Tune v3 & 5 Phong cách giải mã** (*Tự động*, *Chính xác*, *Mượt mà*, *Sáng tạo*, *Thủ công*): nạp **50 bộ tham số đã nâng cấp & xác minh thực tế cho từng câu `#01..#50`** (`36/50` cấu hình hiệu chỉnh trong `PROMPT_TUNED_PROFILES` đồng bộ cả `Seed tái lập` khi chọn từ Dropdown, giữ `block_prompt_ngrams=True` riêng cho nhóm viết tiếp `#01..#10`, đạt **`50/50 Rep-4 = 0.0000`**, **`39/50` dừng EOS (`37/40` SFT; khóa gọn `8..48` token trên 8 câu viết tiếp chống nhảy bài Wiki)** và **`mean Distinct-2 = 0.9974`** trên checkpoint 20M thật) và tự bật **Best-of-4 Batched Candidate Reranking** (`score_generated_candidate` kèm bộ lọc lặp cụm 2 từ `_has_short_phrase_stutter`, phạt nhảy đoạn `\n\n`/cụt câu, lọc câu nhại nghi vấn chưa trả lời, phạt boilerplate web lạc đề & thưởng cấu trúc danh sách — 100% PyTorch tự sinh không gắn đáp án mẫu) cho câu hỏi tự nhập ngoài 50 prompt chuẩn. Bộ kiểm thử tự động toàn repo đạt **`86/86` passed** (gồm `tests/test_app.py` và `tests/test_v2_system.py`). Xuất **bảng xác suất từng token đã sinh** (`P(TB)`) và tốc độ (`tok/s`), `Distinct-1/2`, `Rep-4` qua [`src/eval/metrics.py`](../src/eval/metrics.py).
2. **Tab 2 — Xác suất Token Tiếp theo (Top-N) & Nối chuỗi Top-1:** Hỗ trợ Dropdown 50 prompt chuẩn, **BPE Token Inspector**, **Auto-Tune Tab 2** (tự động đồng bộ mô hình & khuôn SFT theo câu hỏi, giữ `RP=1.15` phần đã nối và `No-Repeat=3-gram`), gọi `GPT.predict_next_token_probs()` (`Top-p = 1.0`, kèm 3 preset và thanh `Temperature`, `Min-p`, `Repetition Penalty`, `No-Repeat N-gram`). Nút **`Nối token Top-1 và phân tích tiếp`** lưu trạng thái bằng chuỗi token ID thật (bảo toàn cả `\n` cuối dòng `↵` và thẻ `<|user|>/<|assistant|>`), đi kèm **Lịch sử nối Top-1**, **`Lùi 1 bước (Undo)`**, **`Đặt lại câu gốc (Reset)`**, chú thích ký hiệu `↵`/`·`/`<|endoftext|>`, khung `Giải thích:` cắt đuôi `0.00%` và chẩn đoán Pre-train.
3. **Tab 3 — Bản đồ Attention Tiếng Việt:** Trích xuất `GPT(..., return_attn_weights=True)` qua `extract_attention_maps()` với **53 câu mẫu** (`3` câu Tuần 5 + đầy đủ **`50` prompt Tab 1**), cầu nối một bấm từ Tab 1, hoặc tự nhập bất kỳ prompt tiếng Việt nào; tự động vẽ lại tức thì khi chọn câu, đổi mô hình/khuôn SFT hoặc thả thanh trượt `(Layer, Head)`. Hỗ trợ nút **`Sinh câu trả lời & Soi Attention`** (`DemoEngine.generate_and_analyze_attention`) sinh câu trả lời thật bằng Auto-Tune v3 / Best-of-4 rồi vẽ ma trận Causal Attention tam giác dưới trên cả **Prompt + Câu trả lời** (hiển thị tới `44` token cuối không nhân đôi thẻ `<|user|>/<|assistant|>`), đồng thời giữ nguyên chuỗi câu trả lời đang soi khi đổi sang head khác (`L3·H1` từ ghép $t-1$, `L5·H5` ngữ cảnh xa, `L4·H5` neo BOS).
4. **Cổng dữ liệu Zero-Fabrication & Nạp trọng số SFT thật:**
   - Bắt buộc tìm thấy `tokenizer.json` thật và checkpoint Pre-train thật qua CLI (`--pretrain-ckpt`, `--tokenizer`), biến môi trường (`MINIGPT_PRETRAIN_CKPT`, `MINIGPT_TOKENIZER_PATH`, `MINIGPT_HF_REPO`), đường dẫn chuẩn trên máy/Kaggle hoặc kho công khai Hugging Face Hub [`bach11/mini-gpt-vi`](https://huggingface.co/bach11/mini-gpt-vi) (`--hf-repo bach11/mini-gpt-vi` tự mặc định tải `gpt_20m_ckpt_best.pt`, `ckpt_sft_best.pt`, `tokenizer.json`); ném `FileNotFoundError` nếu thiếu.
   - Nếu chưa có `ckpt_sft_best.pt` thật từ Thành viên A (khi chạy thuần cục bộ không bật `--hf-repo`), `sft_model` giữ giá trị `None` và hiển thị thông báo trạng thái chờ (tuyệt đối không giả mạo); khi nhận tệp thật từ A hoặc dùng kho [`bach11/mini-gpt-vi`](https://huggingface.co/bach11/mini-gpt-vi), có thể truyền qua `--sft-ckpt`, `MINIGPT_SFT_CKPT`, `--hf-repo bach11/mini-gpt-vi`, hoặc nạp trực tiếp ngay trên Accordion cuối trang mà không cần khởi động lại ứng dụng.

```bash
# Chạy trực tiếp bằng kho Hugging Face Hub công khai (tự tải cả Pre-train, SFT & Tokenizer):
python -u app.py --hf-repo bach11/mini-gpt-vi --host 127.0.0.1 --port 7860

# Hoặc chạy với tệp checkpoint đã tải về máy:
python -u app.py --pretrain-ckpt /path/to/gpt_20m_ckpt_best.pt --sft-ckpt /path/to/ckpt_sft_best.pt --tokenizer /path/to/tokenizer.json --host 127.0.0.1 --port 7860
```

---

## 7. Hệ thống Phục vụ Suy luận & Triển khai v2 (`serving/`, `web/`, `docker/`)

Bên cạnh ứng dụng nghiên cứu Gradio 3 Tab ([`app.py`](../app.py)), hệ thống v2 bổ sung lớp triển khai tách biệt cho môi trường sản phẩm nhẹ và kiểm thử API chuẩn OpenAI:

1. **Xuất & Nạp Trọng số An toàn (`safetensors`):**
   - [`GPT.save_pretrained()`](../src/models/gpt.py) / [`GPT.load_pretrained()`](../src/models/gpt.py) và CLI [`serving/export_safetensors.py`](../serving/export_safetensors.py) tách riêng tensor trọng số ra `model.safetensors` (`~84.3 MB`, loại bỏ hoàn toàn pickle), giữ nguyên **Weight Tying** (`wte.weight.data_ptr() == lm_head.weight.data_ptr()`) và kiểm chứng sai số logits `<= 1e-6`.
2. **Backend FastAPI & Streaming SSE (`serving/`):**
   - [`serving/api.py`](../serving/api.py) + [`serving/engine.py`](../serving/engine.py) cung cấp `/health`, `/v1/models`, `/v1/autotune`, `/v1/chat/completions`, `/v1/generate` (hỗ trợ SSE qua `asyncio.Queue` + [`IncrementalUTF8Decoder`](../serving/streaming.py) chống vỡ dấu tiếng Việt) và `/v1/inspect/next-tokens` (ghép nối từng bước có `token_ids` và `append_token_id`).
   - [`serving/autotune.py`](../serving/autotune.py) tự phân loại prompt (*Hỏi đáp*, *Tóm tắt & Suy luận*, *Giải thích*, *Viết đoạn văn*, *Viết tiếp*) và chấm điểm lọc ứng viên `Best-of-3` (loại câu mẫu Alpaca dịch máy, lỗi dấu nháy lẻ, lặp cụm, boilerplate Wikipedia).
3. **Giao diện Web Chat Tiếng Việt (`web/`) & Docker Compose 5 Dịch vụ ([`compose.yaml`](../compose.yaml)):**
   - Giao diện `v2.3` tách riêng công tắc **Nhớ lịch sử hội thoại nhiều lượt** (mặc định tắt cho SFT 1-lượt để tránh attention copy nguyên văn câu trả lời trước), bộ trượt `Min-p`/`Top-k`/`Top-p`, ngăn **Soi & Ghép từng token tiếp theo** (mặc định hiển thị xác suất softmax gốc `T=1.0` không bị cắt lọc và tự nhận diện khuôn SFT), cùng trang **Trung tâm Kiểm tra Dự án** (`web/dashboard.html`) đọc trạng thái sống và báo cáo từ `verify`.
   - Khởi chạy trọn bộ 5 container bằng một lệnh `docker compose up -d --build --wait` (`model-init` tải HF & xuất `safetensors`, `verify` chạy `86` pytest & tổng hợp bảng `results/`, `api` FastAPI SSE thuần `safetensors`, `lab` Gradio 3 Tab, và `web` Nginx gateway).


