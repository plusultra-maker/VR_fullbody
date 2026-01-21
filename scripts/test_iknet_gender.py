#!/usr/bin/env python3
"""
Test script to verify IKNet gender encoding works correctly
"""

import sys
import torch
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from scripts.train_iknet import IKNet, CONFIG

def test_iknet_with_gender():
    """Test IKNet with gender encoding"""
    print("=" * 80)
    print("Testing IKNet with Gender Encoding")
    print("=" * 80)
    
    # Create model
    model = IKNet(CONFIG)
    model.eval()
    
    batch_size = 4
    
    # Create dummy inputs with gender encoding
    # Body: 10 (shape) + 29*3 (joints) + 2 (gender) = 99
    input_body = torch.randn(batch_size, 99)
    
    # Hand: 10 (shape) + 16*3 (joints) + 2 (gender) = 60
    input_lhand = torch.randn(batch_size, 60)
    input_rhand = torch.randn(batch_size, 60)
    
    print(f"\nInput shapes:")
    print(f"  Body:  {input_body.shape} (expected: {batch_size}, 99)")
    print(f"  LHand: {input_lhand.shape} (expected: {batch_size}, 60)")
    print(f"  RHand: {input_rhand.shape} (expected: {batch_size}, 60)")
    
    # Forward pass
    with torch.no_grad():
        pred_body, pred_lhand, pred_rhand = model(input_body, input_lhand, input_rhand)
    
    print(f"\nOutput shapes:")
    print(f"  Body:  {pred_body.shape} (expected: {batch_size}, 132) - Global(6) + Body(21*6)")
    print(f"  LHand: {pred_lhand.shape} (expected: {batch_size}, 45) - Hand(15*3)")
    print(f"  RHand: {pred_rhand.shape} (expected: {batch_size}, 45) - Hand(15*3)")
    
    # Verify shapes
    assert pred_body.shape == (batch_size, 132), f"Body output shape mismatch: {pred_body.shape}"
    assert pred_lhand.shape == (batch_size, 45), f"LHand output shape mismatch: {pred_lhand.shape}"
    assert pred_rhand.shape == (batch_size, 45), f"RHand output shape mismatch: {pred_rhand.shape}"
    
    print("\n" + "=" * 80)
    print("✅ All tests passed!")
    print("=" * 80)
    
    # Test with different gender encodings
    print("\nTesting gender effect:")
    
    # Create same joint input but different genders
    base_input = torch.randn(1, 97)  # 10 shape + 29*3 joints
    
    # Male: [1, 0]
    input_male = torch.cat([base_input, torch.tensor([[1.0, 0.0]])], dim=1)
    
    # Female: [0, 1]
    input_female = torch.cat([base_input, torch.tensor([[0.0, 1.0]])], dim=1)
    
    # Neutral: [0.5, 0.5]
    input_neutral = torch.cat([base_input, torch.tensor([[0.5, 0.5]])], dim=1)
    
    with torch.no_grad():
        pred_male, _, _ = model(input_male, input_lhand[:1], input_rhand[:1])
        pred_female, _, _ = model(input_female, input_lhand[:1], input_rhand[:1])
        pred_neutral, _, _ = model(input_neutral, input_lhand[:1], input_rhand[:1])
    
    # Calculate differences
    diff_male_female = torch.norm(pred_male - pred_female).item()
    diff_male_neutral = torch.norm(pred_male - pred_neutral).item()
    diff_female_neutral = torch.norm(pred_female - pred_neutral).item()
    
    print(f"  Male vs Female: {diff_male_female:.4f}")
    print(f"  Male vs Neutral: {diff_male_neutral:.4f}")
    print(f"  Female vs Neutral: {diff_female_neutral:.4f}")
    print("\nNote: Differences should be non-zero after training on gender-labeled data")

if __name__ == '__main__':
    test_iknet_with_gender()
