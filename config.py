"""
Global configuration for the Lightweight Federated Explainable Deep Learning
Framework for Real-Time IoT Intrusion Detection.
"""

import os

# ---------------- Paths ----------------
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT_DIR, "data_files")
CHECKPOINT_DIR = os.path.join(ROOT_DIR, "checkpoints")
LOG_DIR = os.path.join(ROOT_DIR, "logs")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

# ---------------- Dataset ----------------
DATASET_NAME = "synthetic_iot"        # options: "synthetic_iot", "nsl_kdd", "cicids2017", "ton_iot"
DATASET_CSV_PATH = None               # set to a real CSV path to use real data
NUM_FEATURES = 41                     # auto-updated by load_dataset() to match whatever data is actually loaded — this is just the synthetic-data starting value
NUM_CLASSES = 5                       # same: auto-updated by load_dataset(); e.g. Normal, DoS, Probe, R2L, U2R for the synthetic default
TEST_SPLIT = 0.2
RANDOM_SEED = 42

# ---------------- Augmentation ----------------
USE_AUGMENTATION = True
AUGMENTATION_METHODS = ["jitter", "mixup", "smote", "time_warp"]
JITTER_SIGMA = 0.03
MIXUP_ALPHA = 0.2
SMOTE_K_NEIGHBORS = 5
AUGMENT_MULTIPLIER = 2                # how many synthetic samples per real sample

# ---------------- Model ----------------
MODEL_NAME = "lightweight_cnn"
CONV_CHANNELS = [16, 32, 64]
KERNEL_SIZE = 3
DROPOUT = 0.3
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-5

# ---------------- Centralized Training ----------------
CENTRAL_EPOCHS = 20
BATCH_SIZE = 64

# ---------------- Federated Learning ----------------
NUM_CLIENTS = 10
CLIENTS_PER_ROUND = 5                 # client sampling fraction per round
FED_ROUNDS = 30
LOCAL_EPOCHS = 3
LOCAL_BATCH_SIZE = 32
NON_IID = True
DIRICHLET_ALPHA = 0.5                 # lower = more non-IID
FED_OPTIMIZER = "fedavg"              # future: "fedprox", "fedadam"

# ---------------- Differential Privacy (DP-FedAvg, optional) ----------------
USE_DP = False                        # toggle client-update DP noise on/off
DP_CLIP_NORM = 1.0                    # per-client update L2 clip threshold
DP_NOISE_MULTIPLIER = 0.0             # 0 = no noise; try 0.01-0.1 for meaningful privacy

# ---------------- Model Compression / Edge Deployment ----------------
PRUNE_AMOUNT = 0.3                    # fraction of conv/linear weights to prune (magnitude-based)
QUANTIZE_DTYPE = "qint8"              # dynamic quantization target dtype
ONNX_OPSET = 13
EXPORT_DIR = os.path.join(ROOT_DIR, "deployment")
os.makedirs(EXPORT_DIR, exist_ok=True)

# ---------------- Explainability ----------------
EXPLAIN_METHOD = "shap"               # "shap" or "lime"
SHAP_BACKGROUND_SAMPLES = 50
LIME_NUM_FEATURES = 10
LIME_NUM_SAMPLES = 500

# ---------------- Real-Time Inference ----------------
STREAM_WINDOW_SIZE = 1                # rows processed per "packet" tick
STREAM_DELAY_SECONDS = 0.0            # simulate delay between packets (0 = as fast as possible)
LATENCY_LOG_PATH = os.path.join(LOG_DIR, "latency_log.csv")

# ---------------- Device ----------------
DEVICE = "cpu"                        # set "cuda" if a GPU is available
