from types import SimpleNamespace

from app.core.config import Settings
from app.training.trainer import MultiLoRATrainer


def _split(lengths, cap=4096, overhead=512):
    stub = SimpleNamespace(
        micro_batch_tokens=cap, settings=Settings(micro_batch_overhead_tokens=overhead)
    )
    rows = [SimpleNamespace(example=SimpleNamespace(length=n)) for n in lengths]
    return [[r.example.length for r in mb] for mb in MultiLoRATrainer._micro_batches(stub, rows)]


def test_every_row_once_sorted_and_within_cap():
    lengths = [500, 37, 480, 300, 250, 100, 90, 60, 50, 1200, 7, 512, 512]
    groups = _split(lengths)
    assert sorted(n for g in groups for n in g) == sorted(lengths)
    assert all(len(g) * g[0] <= 4096 or len(g) == 1 for g in groups)
    flat = [n for g in groups for n in g]
    assert flat == sorted(lengths, reverse=True)


def test_long_and_short_rows_are_not_padded_together():
    # greedy: [500, 480, 60, 50, 40, 30] in one 6x500 = 3000-token batch (59% padding)
    groups = _split([500, 480, 60, 50, 40, 30])
    assert groups == [[500, 480], [60, 50, 40, 30]]


def test_equal_rows_fill_the_cap():
    assert _split([512] * 16) == [[512] * 8, [512] * 8]


def test_row_longer_than_cap_is_alone():
    assert _split([5000, 100, 100]) == [[5000], [100, 100]]
