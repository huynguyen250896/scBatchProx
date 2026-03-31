import torch


LOCAL_EPOCH = 2
LEARNING_RATE = 1e-3
MU_FEDPROX: float = 1e-3
LAMBDA_BATCH_EMB: float = 1e-2
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


