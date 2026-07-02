
import torch
import matplotlib.pyplot as plt

from model import ViT
from utils import get_positional_encodings


def test_visualize_positional_encodings():
    """Visualize the positional encoding formula that is used in
    the Vision Transformer model."""

    plt.imshow(
        get_positional_encodings(100, 300), cmap="hot", interpolation="nearest"
    )
    plt.show()


def test_dummy_model():
    """Test the Vision Transformer model with dummy config."""

    print("Running test...")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = ViT(
        chw=(1, 28, 28),
        num_patches=7,
        num_blocks=2,
        hidden_dim=8,
        num_heads=2,
        out_dim=10
    ).to(device)

    x = torch.randn(7, 1, 28, 28)
    res = model(x)

    print("Result:", res.shape)  # expected torch.Size([7, 10])


if __name__ == '__main__':

    # Test 1: visualize a sine positional encoding formula.
    test_visualize_positional_encodings()

    # Test 2: test the model with dummy config.
    test_dummy_model()
    