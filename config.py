import os

import torch

# ---------- Đường dẫn (tính theo thư mục chứa file này, chạy từ đâu cũng được) ----------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, 'data', 'data1.json')
CKPT_PATH = os.path.join(BASE_DIR, 'checkpoints', 'best.pth')
LOG_DIR = os.path.join(BASE_DIR, 'logs')
OUTPUT_DIR = os.path.join(BASE_DIR, 'outputs')

# ---------- Dữ liệu ----------
SEED = 42
MIN_FREQ = 3          # chỉ giữ từ xuất hiện > MIN_FREQ lần trong tập train
AUG_PROB = 0.3        # tỉ lệ câu có dấu trong tập train bị bỏ dấu khi lấy mẫu
LABELS = ['Negative', 'Positive']

# ---------- Mô hình ----------
n_head = 8
n_embb = 64
n_layer = 4
block_size = 18
dropout = 0.3
trans_dropout = 0.15  # dropout trong transformer, nhẹ hơn head
num_class = 2

# ---------- Huấn luyện ----------
max_epoch = 100
batch_size = 16
start_lr = 7e-4
end_lr = 7e-6
base_epoch = 7        # số epoch warmup
weight_decay = 0.3
label_smoothing = 0.1

device = 'cuda:0' if torch.cuda.is_available() else 'cpu'


def model_config():
    """Các tham số cần để dựng lại mô hình, được lưu kèm checkpoint."""
    return dict(n_head=n_head, n_embb=n_embb, n_layer=n_layer, block_size=block_size,
                dropout=dropout, trans_dropout=trans_dropout, num_class=num_class)
