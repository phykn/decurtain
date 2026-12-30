from ..core.operators import DIRECTION_STEPS as PARALLEL_OFFSETS

ALL_DIRECTIONS = tuple(PARALLEL_OFFSETS)
CROSS_OFFSETS = {
    0: (0, 1),
    1: (1, -2),
    2: (1, -1),
    3: (1, 2),
    4: (1, 1),
}

NORMAL_MAD_SCALE = 0.6744897501960817
MIN_DIRECTION_SCORE = 1.35
EPS = 1e-9
