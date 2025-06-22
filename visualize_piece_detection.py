#!/usr/bin/env python3
"""
Piece Detection Model Visualizer for HuggingFace Dataset
- Loads the trained model from HuggingFace dataset training
- Visualizes predictions on real chess board images
- Shows 4-panel analysis like the original visualizer
"""

import torch
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import random
from datasets import load_dataset
import chess

# Import the model architecture from the training script
from chess_hf_model import ChessPieceDetectionModel, HuggingFaceChessDataset

class HFPieceDetectionVisualizer:
    """Visualizer for the piece detection model trained on HuggingFace data."""

    def __init__(self, model_path):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        print(f"📦 Loading piece detection model from {model_path}...")
        checkpoint = torch.load(model_path, map_location=self.device)

        self.piece_to_idx = checkpoint['piece_to_idx']
        self.idx_to_piece = checkpoint['idx_to_piece']
        num_pieces = checkpoint['num_pieces']

        # Initialize the model architecture
        self.model = ChessPieceDetectionModel(num_pieces=num_pieces)
        self.model.load_state_dict(checkpoint['model_state_dict'], strict=False)
        self.model.to(self.device)
        self.model.eval()

        # Define the transform to be applied to images before inference
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        # Load a sample of the HuggingFace dataset for visualization
        print("🔄 Loading HuggingFace dataset for visualization...")
        self.dataset = HuggingFaceChessDataset(split='train', transform=None, max_samples=1000)
        
        print(f"✅ Model loaded and ready for visualization on {self.device}.")
        print(f"📊 Dataset loaded with {len(self.dataset)} samples.")

    def predict_board(self, image_tensor):
        """Run inference on a single image tensor and return predictions."""
        with torch.no_grad():
            if image_tensor.dim() == 3:
                image_tensor = image_tensor.unsqueeze(0)
            image_tensor = image_tensor.to(self.device)
            
            logits = self.model(image_tensor)
            probabilities = torch.softmax(logits, dim=2).squeeze()
            predictions = torch.argmax(probabilities, dim=1)
            confidences = torch.max(probabilities, dim=1)[0]
            
            return predictions.cpu(), confidences.cpu()

    def create_board_visualization(self, predictions, actual_pieces, confidences, original_image, puzzle_info):
        """Creates the 4-panel visualization for a single prediction."""
        fig, axes = plt.subplots(2, 2, figsize=(12, 12))
        
        # Coordinate system alignment fix
        pred_grid = np.flipud(predictions.numpy().reshape(8, 8))
        actual_grid = np.flipud(actual_pieces.numpy().reshape(8, 8))
        conf_grid = np.flipud(confidences.numpy().reshape(8, 8))
        correct_grid = (pred_grid == actual_grid)

        # Panel 1: AI Predictions
        axes[0, 0].imshow(pred_grid, cmap='tab20c', vmin=0, vmax=12)
        axes[0, 0].set_title("AI Prediction", fontsize=14, fontweight='bold')

        # Panel 2: Actual Training Image
        axes[0, 1].imshow(original_image)
        axes[0, 1].set_title("Original Chess Board", fontsize=14, fontweight='bold')
        axes[0, 1].set_xticks([])
        axes[0, 1].set_yticks([])

        # Panel 3: Prediction Confidence
        im_conf = axes[1, 0].imshow(conf_grid, cmap='viridis', vmin=0, vmax=1)
        axes[1, 0].set_title("Prediction Confidence", fontsize=14, fontweight='bold')
        plt.colorbar(im_conf, ax=axes[1, 0], fraction=0.046, pad=0.04)

        # Panel 4: Correct vs. Wrong
        axes[1, 1].imshow(correct_grid, cmap='RdYlGn', vmin=0, vmax=1)
        axes[1, 1].set_title("Correct vs. Wrong", fontsize=14, fontweight='bold')

        # Add text annotations
        for r in range(8):
            for c in range(8):
                pred_piece = self.idx_to_piece[pred_grid[r, c]]
                if pred_piece != 'empty':
                    axes[0, 0].text(c, r, pred_piece, ha='center', va='center', 
                                   color='white', fontweight='bold', fontsize=9)
                
                conf = conf_grid[r, c]
                axes[1, 0].text(c, r, f'{conf:.1f}', ha='center', va='center', 
                               fontsize=8, color='black' if conf > 0.7 else 'white')
                
                axes[1, 1].text(c, r, '✓' if correct_grid[r, c] else '✗', 
                               ha='center', va='center', fontsize=14, color='black')

        # Set up chess coordinates
        for ax in [axes[0, 0], axes[1, 0], axes[1, 1]]:
            ax.set_xticks(range(8), "abcdefgh")
            ax.set_yticks(range(8), "87654321")

        # Calculate and display accuracy
        accuracy = np.mean(correct_grid) * 100
        
        # Add puzzle information to the title
        title = f"Piece Detection Analysis (Accuracy: {accuracy:.2f}%)\n"
        title += f"Active Color: {puzzle_info['active_color']} | "
        title += f"Best Move: {puzzle_info['best_continuation'][:20]}..."
        
        fig.suptitle(title, fontsize=14, fontweight='bold')
        plt.tight_layout(rect=[0, 0, 1, 0.94])
        plt.show()

    def run_visualization(self, num_examples=3):
        """Selects random examples and runs the visualization process."""
        print(f"\n🔍 Visualizing {num_examples} random examples...")
        
        if len(self.dataset) < num_examples:
            num_examples = len(self.dataset)
            
        indices = random.sample(range(len(self.dataset)), num_examples)
        
        for i, idx in enumerate(indices):
            print(f"\n--- Analyzing example {i+1} (Dataset index: {idx}) ---")
            
            # Get the data from HuggingFace dataset
            data = self.dataset[idx]
            
            # Get the original image (without transforms)
            original_image = data['image']
            if hasattr(original_image, 'size'):
                # It's a PIL Image, convert to array for display
                original_image = np.array(original_image)
            
            # Apply transforms for model input
            image_tensor = self.transform(data['image'])
            
            # Make prediction using the transformed tensor
            predictions, confidences = self.predict_board(image_tensor)
            
            # Prepare puzzle information
            puzzle_info = {
                'active_color': data['active_color'],
                'best_continuation': data['best_continuation'],
                'board_state': data['board_state']
            }
            
            # Print some debug info
            print(f"Board state: {data['board_state']}")
            print(f"Active color: {data['active_color']}")
            print(f"Best continuation: {data['best_continuation']}")
            
            # Visualize
            self.create_board_visualization(
                predictions=predictions,
                actual_pieces=data['piece_positions'],
                confidences=confidences,
                original_image=original_image,
                puzzle_info=puzzle_info
            )

    def analyze_model_performance(self, num_samples=100):
        """Analyze overall model performance on a subset of the dataset."""
        print(f"\n📊 Analyzing model performance on {num_samples} samples...")
        
        total_accuracy = 0
        piece_accuracies = {piece: {'correct': 0, 'total': 0} for piece in self.idx_to_piece.values()}
        
        sample_indices = random.sample(range(len(self.dataset)), min(num_samples, len(self.dataset)))
        
        for i, idx in enumerate(sample_indices):
            if i % 20 == 0:
                print(f"  Processing sample {i}/{len(sample_indices)}")
            
            data = self.dataset[idx]
            image_tensor = self.transform(data['image'])
            predictions, _ = self.predict_board(image_tensor)
            
            actual = data['piece_positions']
            correct = (predictions == actual).sum().item()
            total = len(actual)
            
            accuracy = correct / total
            total_accuracy += accuracy
            
            # Track per-piece accuracy
            for j in range(64):
                actual_piece = self.idx_to_piece[actual[j].item()]
                predicted_piece = self.idx_to_piece[predictions[j].item()]
                
                piece_accuracies[actual_piece]['total'] += 1
                if actual_piece == predicted_piece:
                    piece_accuracies[actual_piece]['correct'] += 1
        
        # Calculate and display results
        avg_accuracy = total_accuracy / len(sample_indices) * 100
        print(f"\n🎯 Overall Model Performance:")
        print(f"   Average accuracy: {avg_accuracy:.2f}%")
        print(f"   Samples analyzed: {len(sample_indices)}")
        
        print(f"\n📋 Per-piece Accuracy:")
        for piece, stats in piece_accuracies.items():
            if stats['total'] > 0:
                piece_acc = stats['correct'] / stats['total'] * 100
                print(f"   {piece:>6}: {piece_acc:>6.1f}% ({stats['correct']}/{stats['total']})")
        
        return avg_accuracy, piece_accuracies

def main():
    """Main function to run the visualizer."""
    print("--- Chess Piece Detection Visualizer (HuggingFace Dataset) ---")
    
    model_path = "models/piece_detection_hf_model.pth"
    
    if not os.path.exists(model_path):
        print(f"❌ Error: Model file not found at '{model_path}'")
        print("   Please train the model first using the HuggingFace dataset training script.")
        return

    try:
        visualizer = HFPieceDetectionVisualizer(model_path)
        
        while True:
            print("\n" + "="*60)
            print("Choose an option:")
            print("1. Visualize random examples")
            print("2. Analyze model performance")
            print("3. Exit")
            choice = input("Enter your choice (1-3): ").strip()
            
            if choice == '1':
                num_examples = input("How many examples to visualize? (default: 3): ").strip()
                num_examples = int(num_examples) if num_examples else 3
                visualizer.run_visualization(num_examples=num_examples)
                
            elif choice == '2':
                num_samples = input("How many samples to analyze? (default: 100): ").strip()
                num_samples = int(num_samples) if num_samples else 100
                visualizer.analyze_model_performance(num_samples=num_samples)
                
            elif choice == '3':
                print("👋 Goodbye!")
                break
                
            else:
                print("❌ Invalid choice. Please enter 1, 2, or 3.")
                
    except Exception as e:
        print(f"❌ Error: {e}")
        print("Make sure you have the required dependencies:")
        print("   pip install torch torchvision datasets matplotlib pillow")

if __name__ == "__main__":
    import os
    main()