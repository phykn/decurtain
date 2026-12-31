from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor

import torch


def run_parallel(function: Callable, items: Iterable) -> list:
    """Return the result for each item. NumPy and OpenCV let threads run side by side."""
    items = list(items)
    workers = min(len(items), torch.get_num_threads())
    if workers < 2:
        return [function(item) for item in items]
    with ThreadPoolExecutor(workers) as executor:
        return list(executor.map(function, items))
