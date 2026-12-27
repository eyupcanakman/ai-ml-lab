"""insert_t: a t (2) lands right before each marked bit, every original bit
keeps its order, and pos says where each bit landed."""
import torch

from build_bit_model import PAUSE, insert_t


def test_insert_t():
    bits = torch.tensor([[1, 0, 1, 1, 0]])
    m = torch.tensor([[False, True, False, False, True]])
    seq, pos = insert_t(bits, m)
    assert seq[0, :7].tolist() == [1, PAUSE, 0, 1, 1, PAUSE, 0]
    assert pos[0].tolist() == [0, 2, 3, 4, 6]
    assert (seq[0, pos[0]] == bits[0]).all()
    assert (seq[0, 7:] == -1).all()


def test_no_marks_is_identity():
    bits = torch.randint(0, 2, (3, 50))
    seq, pos = insert_t(bits, torch.zeros_like(bits, dtype=torch.bool))
    assert torch.equal(seq[:, :50], bits)
    assert pos.tolist() == [list(range(50))] * 3


if __name__ == "__main__":
    test_insert_t()
    test_no_marks_is_identity()
    print("ok")
