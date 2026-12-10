# Phân loại cảm xúc review khách sạn tiếng Việt

Mô hình Transformer kiểu GPT (attention 2 chiều, tự huấn luyện từ đầu) phân loại review khách sạn tiếng Việt thành **Khen (Positive, 1)** hoặc **Chê (Negative, 0)**. Hỗ trợ cả câu có dấu và không dấu. Kèm giao diện demo bằng Streamlit.

## Kết quả

Checkpoint `checkpoints/best.pth` (epoch 14, chọn theo dev loss thấp nhất):

| Tập | Số câu | Accuracy |
|---|---|---|
| Dev | 772 | 97,02% |
| Test | 772 | 95,60% |

Confusion matrix: `outputs/confusion_matrix_dev.png`, `outputs/confusion_matrix_test.png`. Các câu test đoán sai hoặc thiếu tự tin: `outputs/test_errors.csv`.

## Cấu trúc thư mục

```
├── config.py         # siêu tham số, đường dẫn
├── dataset.py        # đọc data, chia train/dev/test, vocab, augment bỏ dấu, DataLoader
├── model.py          # mô hình GPT
├── utils.py          # logger, lịch learning rate, seed, lưu/nạp checkpoint
├── train.py          # huấn luyện, lưu checkpoint tốt nhất + biểu đồ loss/accuracy
├── evaluate.py       # accuracy, classification report, confusion matrix, câu đoán sai
├── infer.py          # dự đoán câu bất kỳ (dòng lệnh) + lớp Predictor
├── app.py            # giao diện demo Streamlit
├── data/data1.json   # 7.719 review đã gán nhãn
└── checkpoints/best.pth
```

## Cài đặt

```bash
pip install -r requirements.txt
```

## Sử dụng

```bash
python train.py                 # huấn luyện (mặc định 100 epoch), lưu checkpoints/best.pth
python evaluate.py              # đánh giá trên dev/test, lưu kết quả vào outputs/
python infer.py "phòng sạch sẽ, nhân viên thân thiện"
streamlit run app.py            # mở giao diện demo
```

## Dữ liệu

`data/data1.json` là danh sách các phần tử `{"text": ..., "label": 0 | 1}`. Data được xáo trộn với seed 42 rồi chia 80% train, 10% dev, 10% test.

Quy tắc gán nhãn: câu có dù chỉ một ý chê thì gán 0. Ngoại lệ: câu nêu sự cố nhưng nói rõ là đã được khắc phục ngay thì gán 1.

## Mô hình

- Tách từ theo khoảng trắng. Vocab gồm các từ xuất hiện hơn 3 lần trong tập train (tính cả dạng bỏ dấu), cộng thêm `UNK` và `PAD`. Mỗi câu được cắt hoặc đệm về 18 token.
- Embedding token + vị trí → 4 block Transformer (8 head, `n_embb` = 64, attention 2 chiều) → LayerNorm → mean pooling → Linear + BatchNorm + ReLU + Dropout → Linear 2 lớp. Tổng khoảng 347 nghìn tham số.
- Huấn luyện: AdamW (weight decay 0,3), warmup 7 epoch rồi giảm learning rate theo cosine từ 7e-4 xuống 7e-6, label smoothing 0,1, cắt gradient ở 1,0, batch size 16.
- Augment: 30% số câu train có dấu được bỏ dấu ngẫu nhiên khi lấy mẫu, giúp mô hình hiểu câu không dấu.

## Ghi chú

- Khi suy luận (`infer.py`, `app.py`), câu nhập vào được đổi sang chữ thường và tách dấu câu khỏi chữ (`"đẹp, sạch"` → `"đẹp , sạch"`) cho giống định dạng của data.
- `utils.load_checkpoint` nạp được cả checkpoint cũ xuất từ notebook Colab (không lưu config): kích thước mô hình được suy ra từ trọng số, riêng `n_head` lấy theo `config.py`.
- Mô hình còn yếu với câu kể sự cố nhưng đã được khắc phục, ví dụ "remote hết pin nhưng nhân viên mang pin mới lên ngay" bị đoán là Chê.
