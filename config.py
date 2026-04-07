import torch


LOCAL_EPOCH = 2
LEARNING_RATE = 1e-3

# giữ model local không lệch quá xa global
# nếu batch effect mạnh → tăng lên 1e-2
MU_FEDPROX: float = 1e-3

#cái này regularize batch embedding
# nhẹ: 1e-3
# chuẩn: 1e-2
# mạnh: 5e-2
LAMBDA_BATCH_EMB: float = 1e-2

BATCH_SIZE = 256

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


