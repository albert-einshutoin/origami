"""Registered constants of the R13 kill test (docs/experiment-log.md, "R13 pre-registration").

Every number here is part of the pre-registration. Changing one after a run has started makes the run a
different experiment: record it as an amendment before any run, never after.
"""

from __future__ import annotations

from origami.paths import MODEL_ID, MODEL_REVISION

MODEL = MODEL_ID
REVISION = MODEL_REVISION
LAYERS = (12, 13, 14, 15)
N_FF = 3072
KEEP = 0.5
K = round(KEEP * N_FF)  # 1536 kept neurons per layer, as variants.Variant.kept

# Training budget, equal for both trained arms: tokens and steps, never wall-clock. The runner refuses a comparison
# unless both trained arms record exactly STEPS steps and TOKENS tokens.
SEQ_LEN = 512
BATCH = 8  # sequences per optimizer step
MICRO_BATCH = 4  # sequences per forward/backward; BATCH // MICRO_BATCH accumulation steps
STEPS = 1024
TOKENS = STEPS * BATCH * SEQ_LEN  # 4,194,304 input tokens per trained arm
WARMUP = 32  # linear warmup steps, then constant
CLIP = 1.0  # global grad-norm clip over the arm's trainable tensors
CHECKPOINT_EVERY = 128  # steps

# Arm "lora": fixed structure (activation + LS) plus LoRA on the reduced FFN projections of LAYERS.
LORA_RANK = 16
LORA_ALPHA = 32
LORA_LR = 2e-4
LORA_TARGETS = ("gate_proj", "up_proj", "down_proj")

# Arm "l0": hard-concrete gates (Louizos et al. 2018) over the N_FF neurons of each layer in LAYERS; base frozen.
BETA = 2.0 / 3.0
GAMMA = -0.1
ZETA = 1.1
LOG_ALPHA_INIT = 3.0
GATE_LR = 1e-2
LAMBDA_LR = 1e-2  # Lagrange multipliers, gradient ascent
RAMP_FRACTION = 0.75  # target keep goes linearly from 1.0 to KEEP over the first 75 % of steps, then holds

# Activation + LS (arm "ls" and the start of arm "lora").
GRAM_WINDOW = 2048  # rawgram.WINDOW
GRAM_FIT_TOKENS = 262_144  # first tokens of the train split (128 windows of 2,048)
RIDGE_GRID = (1e-6, 1e-4, 1e-2, 1e-1)  # q5.RIDGE_GRID; chosen on the validation-split Gram

# Scoring: WikiText-2 test split, every full window.
CONTEXT = 2048
STRIDE = 2048
TEST_TOKENS = 299_078  # the pinned test split under the pinned tokenizer (read 2026-12-14)
N_WINDOWS = 146  # full windows of CONTEXT in TEST_TOKENS; every arm is scored on exactly these
SE_MULTIPLIER = 2.0  # PASS needs mean difference < -2 SE against both comparison arms

SEED = 0
ATTN_IMPLEMENTATION = "eager"  # deterministic backward; sdpa kernels may not be
ARMS = ("base", "ls", "lora", "l0")
VERDICT_ARMS = ("ls", "lora")  # the candidate "l0" is compared with each
