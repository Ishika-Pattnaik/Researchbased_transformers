import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from selfmade import *

def test_positional_embeddings():
    print("Testing Positional Embeddings...")
    pe = positional_embeddings(d_model=512, max_len=100, dropout=0.0)
    x = torch.randn(2, 10, 512)  # [batch, seq_len, d_model]
    output = pe(x)
    
    assert output.shape == x.shape, f"Shape mismatch: {output.shape} vs {x.shape}"
    # Check that positional encodings are deterministic
    output2 = pe(x)
    assert torch.allclose(output, output2), "Positional encodings should be deterministic"
    print("✓ Positional embeddings passed")


def test_attention_shapes():
    print("\nTesting Multi-Head Attention Shapes...")
    mha = MultiHead_Attention(d_model=512, n_heads=8, dropout=0.0)
    q = k = v = torch.randn(2, 10, 512)  # [batch, seq_len, d_model]
    output = mha(q, k, v)
    
    assert output.shape == (2, 10, 512), f"Output shape mismatch: {output.shape}"
    print("✓ Attention shapes passed")


def test_attention_masking():
    print("\nTesting Attention Masking...")
    mha = MultiHead_Attention(d_model=64, n_heads=4, dropout=0.0)
    x = torch.randn(1, 5, 64)
    
    # Create a mask that blocks last 2 positions
    mask = torch.ones(1, 1, 5, 5)
    mask[:, :, :, 3:] = 0
    
    output_masked = mha(x, x, x, mask=mask)
    output_unmasked = mha(x, x, x, mask=None)
    
    # Outputs should differ when masking is applied
    assert not torch.allclose(output_masked, output_unmasked), "Masking has no effect"
    print("✓ Attention masking passed")


def test_encoder_layer():
    print("\nTesting Encoder Layer...")
    layer = EncoderLayer(d_model=512, n_heads=8, d_ff=2048, dropout=0.0)
    x = torch.randn(2, 10, 512)
    output = layer(x)
    
    assert output.shape == x.shape, f"Shape mismatch: {output.shape}"
    # Test gradient flow
    loss = output.sum()
    loss.backward()
    print("✓ Encoder layer passed")


def test_full_encoder():
    print("\nTesting Full Encoder...")
    vocab_size = 1000
    encoder = Encoder(vocab_size=vocab_size, d_model=512, N=6, n_heads=8)
    
    # Create sample input (batch_size=2, seq_len=15)
    src = torch.randint(0, vocab_size, (2, 15))
    output = encoder(src)
    
    assert output.shape == (2, 15, 512), f"Output shape mismatch: {output.shape}"
    print("✓ Full encoder passed")


def test_gradient_flow():
    print("\nTesting Gradient Flow...")
    encoder = Encoder(vocab_size=100, d_model=128, N=2, n_heads=4)
    src = torch.randint(0, 100, (4, 10))
    
    output = encoder(src)
    loss = output.mean()
    loss.backward()
    
    # Check that all parameters have gradients
    for name, param in encoder.named_parameters():
        assert param.grad is not None, f"No gradient for {name}"
        assert not torch.isnan(param.grad).any(), f"NaN gradient in {name}"
    
    print("✓ Gradient flow passed")


def test_different_sequence_lengths():
    print("\nTesting Different Sequence Lengths...")
    encoder = Encoder(vocab_size=100, d_model=128, N=2, n_heads=4)
    
    for seq_len in [5, 10, 20, 50]:
        src = torch.randint(0, 100, (2, seq_len))
        output = encoder(src)
        assert output.shape == (2, seq_len, 128), f"Failed for seq_len={seq_len}"
    
    print("✓ Different sequence lengths passed")


def test_padding_mask():
    print("\nTesting Padding Mask...")
    encoder = Encoder(vocab_size=100, d_model=128, N=2, n_heads=4, dropout=0.0)
    
    # Sequence: [1, 2, 3, 0, 0] where 0 is padding
    src = torch.tensor([[1, 2, 3, 0, 0], [1, 2, 0, 0, 0]])
    
    # Create padding mask (1 for real tokens, 0 for padding)
    pad_mask = (src != 0).unsqueeze(1).unsqueeze(2)  # [B, 1, 1, L]
    
    output_masked = encoder(src, src_mask=pad_mask)
    output_unmasked = encoder(src)
    
    # With proper masking, outputs should differ
    assert not torch.allclose(output_masked, output_unmasked, atol=1e-5), \
        "Padding mask has no effect"
    
    print("✓ Padding mask passed")


def test_overfitting_tiny_dataset():
    """Test if model can overfit a tiny dataset (sanity check)"""
    print("\nTesting Overfitting Capability...")
    
    vocab_size = 50
    encoder = Encoder(vocab_size=vocab_size, d_model=128, N=2, n_heads=4, dropout=0.0)
    
    # Tiny dataset: 3 sequences
    data = torch.randint(0, vocab_size, (3, 10))
    targets = torch.randn(3, 10, 128)  # Random targets
    
    optimizer = torch.optim.Adam(encoder.parameters(), lr=0.001)
    
    initial_loss = None
    for epoch in range(50):
        optimizer.zero_grad()
        output = encoder(data)
        loss = F.mse_loss(output, targets)
        
        if initial_loss is None:
            initial_loss = loss.item()
        
        loss.backward()
        optimizer.step()
    
    final_loss = loss.item()
    assert final_loss < initial_loss * 0.5, \
        f"Model should overfit tiny dataset. Initial: {initial_loss:.4f}, Final: {final_loss:.4f}"
    
    print(f"✓ Overfitting test passed (loss: {initial_loss:.4f} → {final_loss:.4f})")


# Run all tests
if __name__ == "__main__":
    print("="*60)
    print("TRANSFORMER ENCODER TEST SUITE")
    print("="*60)
    
    test_positional_embeddings()
    test_attention_shapes()
    test_attention_masking()
    test_encoder_layer()
    test_full_encoder()
    test_gradient_flow()
    test_different_sequence_lengths()
    test_padding_mask()
    test_overfitting_tiny_dataset()
    
    print("\n" + "="*60)
    print("ALL TESTS PASSED! ✓")
    print("="*60)