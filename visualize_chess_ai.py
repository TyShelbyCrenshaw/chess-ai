#!/usr/bin/env python3
"""
Updated Chess AI Training Visualizer
Shows what the AI sees with professional piece rendering
Compatible with the new professional chess piece system
"""

import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image, ImageDraw, ImageFont
import json
import os
import hashlib
from pathlib import Path
import chess
import chess.svg
import numpy as np
import matplotlib.pyplot as plt
import random

# Import our model classes (try multiple versions for compatibility)
try:
    from train_chess_ai_organized import ChessDataset, UnifiedChessAI
except ImportError:
    try:
        from organized_training_script import ChessDataset, UnifiedChessAI
    except ImportError:
        try:
            from train_chess_ai import ChessDataset, UnifiedChessAI
        except ImportError:
            print("❌ Could not import model classes!")
            print("Make sure one of the training scripts is available")
            exit(1)

# Import the professional piece renderer
try:
    from generate_professional_data import ProfessionalChessPieceRenderer
except ImportError:
    try:
        from professional_chess_renderer import ChessPieceRenderer as ProfessionalChessPieceRenderer
    except ImportError:
        print("⚠️  Professional renderer not found, using fallback")
        ProfessionalChessPieceRenderer = None

class ChessAIVisualizerProfessional:
    """Enhanced visualizer for professional chess piece rendering"""
    
    def __init__(self, model_path, data_dir):
        self.data_dir = Path(data_dir)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load the trained model
        print("📦 Loading trained model...")
        checkpoint = torch.load(model_path, map_location=self.device)
        
        self.move_to_idx = checkpoint['move_to_idx']
        self.idx_to_move = checkpoint['idx_to_move']
        num_moves = checkpoint['num_moves']
        
        # Create and load model
        self.model = UnifiedChessAI(num_moves=num_moves)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()
        
        # Load dataset
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        self.dataset = ChessDataset(
            data_dir=data_dir,
            metadata_file=os.path.join(data_dir, 'training_data.json'),
            transform=transform
        )
        
        # Initialize professional renderer for reference images
        if ProfessionalChessPieceRenderer:
            self.professional_renderer = ProfessionalChessPieceRenderer(image_size=400)
            print("🎨 Professional piece renderer loaded")
        else:
            self.professional_renderer = None
            print("⚠️  Using fallback renderer")
        
        print(f"✅ Model loaded with {num_moves} possible moves")
        print(f"📊 Dataset has {len(self.dataset)} positions")
    
    def predict_with_confidence(self, image):
        """Get model prediction with confidence scores"""
        with torch.no_grad():
            if len(image.shape) == 3:
                image = image.unsqueeze(0)  # Add batch dimension
            
            image = image.to(self.device)
            
            # Get raw predictions
            logits = self.model(image)
            
            # Convert to probabilities
            probabilities = F.softmax(logits, dim=1)
            
            # Get top predictions
            top_probs, top_indices = torch.topk(probabilities, k=5)
            
            return {
                'logits': logits.cpu(),
                'probabilities': probabilities.cpu(),
                'top_probs': top_probs.cpu(),
                'top_indices': top_indices.cpu()
            }
    
    def create_reference_board_image(self, fen_string):
        """Create a reference chess board image using professional rendering"""
        if self.professional_renderer:
            try:
                board = chess.Board(fen_string)
                return self.professional_renderer.create_board_image(board)
            except Exception as e:
                print(f"Error creating professional board: {e}")
        
        # Fallback to simple board
        return self.create_simple_board_fallback(fen_string)
    
    def create_simple_board_fallback(self, fen_string):
        """Fallback board creation if professional renderer fails"""
        try:
            board = chess.Board(fen_string)
            
            img_size = 400
            image = Image.new('RGB', (img_size, img_size), color='white')
            draw = ImageDraw.Draw(image)
            
            square_size = img_size // 8
            
            # Draw board squares
            for row in range(8):
                for col in range(8):
                    x1 = col * square_size
                    y1 = row * square_size
                    x2 = x1 + square_size
                    y2 = y1 + square_size
                    
                    # Standard board colors
                    if (row + col) % 2 == 0:
                        color = (240, 217, 181)  # Light squares
                    else:
                        color = (181, 136, 99)   # Dark squares
                    
                    draw.rectangle([x1, y1, x2, y2], fill=color)
            
            # Simple piece symbols with better visibility
            piece_symbols = {
                'white': {'K': '♔', 'Q': '♕', 'R': '♖', 'B': '♗', 'N': '♘', 'P': '♙'},
                'black': {'K': '♚', 'Q': '♛', 'R': '♜', 'B': '♝', 'N': '♞', 'P': '♟'}
            }
            
            # Try to load a larger font
            try:
                font = ImageFont.truetype("arial.ttf", 48)
            except:
                try:
                    font = ImageFont.truetype("arial.ttf", 36)
                except:
                    font = ImageFont.load_default()
            
            # Place pieces with better positioning
            for square in chess.SQUARES:
                piece = board.piece_at(square)
                if piece:
                    col = chess.square_file(square)
                    row = 7 - chess.square_rank(square)
                    
                    x = col * square_size + square_size // 2
                    y = row * square_size + square_size // 2
                    
                    piece_type = piece.symbol().upper()
                    color_key = 'white' if piece.color == chess.WHITE else 'black'
                    symbol = piece_symbols[color_key].get(piece_type, '?')
                    
                    # Enhanced piece visibility
                    outline_color = (0, 0, 0) if piece.color == chess.WHITE else (255, 255, 255)
                    piece_color = (255, 255, 255) if piece.color == chess.WHITE else (0, 0, 0)
                    
                    # Thick outline for better visibility
                    for dx in [-2, -1, 0, 1, 2]:
                        for dy in [-2, -1, 0, 1, 2]:
                            if dx != 0 or dy != 0:
                                try:
                                    draw.text((x + dx, y + dy), symbol, fill=outline_color, font=font, anchor="mm")
                                except:
                                    draw.text((x + dx, y + dy), symbol, fill=outline_color, font=font)
                    
                    # Draw main piece
                    try:
                        draw.text((x, y), symbol, fill=piece_color, font=font, anchor="mm")
                    except:
                        draw.text((x, y), symbol, fill=piece_color, font=font)
            
            return image
            
        except Exception as e:
            print(f"Error creating fallback board: {e}")
            return self.create_emergency_board()
    
    def create_emergency_board(self):
        """Emergency fallback - just a checkerboard"""
        img_size = 400
        image = Image.new('RGB', (img_size, img_size), color='white')
        draw = ImageDraw.Draw(image)
        
        square_size = img_size // 8
        for row in range(8):
            for col in range(8):
                x1 = col * square_size
                y1 = row * square_size
                x2 = x1 + square_size
                y2 = y1 + square_size
                
                if (row + col) % 2 == 0:
                    color = (240, 217, 181)
                else:
                    color = (181, 136, 99)
                
                draw.rectangle([x1, y1, x2, y2], fill=color)
        
        return image
    
    def load_actual_training_image(self, png_filename):
        """Load the actual PNG file that was used for training"""
        png_path = self.data_dir / "images" / png_filename
        
        try:
            if png_path.exists():
                return Image.open(png_path).convert('RGB')
            else:
                print(f"⚠️  Training image not found: {png_path}")
                return None
        except Exception as e:
            print(f"Error loading training image {png_filename}: {e}")
            return None
    
    def visualize_predictions(self, num_examples=6):
        """Show multiple examples with professional piece rendering"""
        print(f"🔍 Visualizing {num_examples} predictions with professional pieces...")
        
        # Select random examples
        indices = random.sample(range(len(self.dataset)), num_examples)
        
        fig, axes = plt.subplots(2, num_examples, figsize=(4*num_examples, 8))
        if num_examples == 1:
            axes = axes.reshape(-1, 1)
        
        for i, idx in enumerate(indices):
            # Get data
            data = self.dataset[idx]
            image = data['image']
            correct_move = data['move_san']
            fen = data['fen']
            
            # Get AI prediction
            predictions = self.predict_with_confidence(image)
            
            # Get top prediction
            predicted_idx = predictions['top_indices'][0][0].item()
            predicted_move = self.idx_to_move[predicted_idx]
            confidence = predictions['top_probs'][0][0].item() * 100
            
            # TOP ROW: Reference board (clean professional rendering)
            reference_board = self.create_reference_board_image(fen)
            axes[0, i].imshow(reference_board)
            axes[0, i].set_title(f"Reference Position {idx}\n{fen[:30]}...", fontsize=10)
            axes[0, i].axis('off')
            
            # BOTTOM ROW: Actual training image (what AI sees)
            # Try to load the actual PNG file first
            metadata_item = self.dataset.metadata[idx]
            actual_training_image = self.load_actual_training_image(metadata_item['png_file'])
            
            if actual_training_image:
                # Show the actual training PNG
                axes[1, i].imshow(actual_training_image)
                image_source = "Actual Training PNG"
            else:
                # Fallback to processed tensor image
                input_image = image.permute(1, 2, 0)  # CHW -> HWC
                # Denormalize
                mean = torch.tensor([0.485, 0.456, 0.406])
                std = torch.tensor([0.229, 0.224, 0.225])
                input_image = input_image * std + mean
                input_image = torch.clamp(input_image, 0, 1)
                axes[1, i].imshow(input_image)
                image_source = "Processed Tensor"
            
            # Color-code the prediction
            if predicted_move == correct_move:
                title_color = 'green'
                result = "✅ CORRECT"
            else:
                title_color = 'red'
                result = "❌ WRONG"
            
            title = f"{result}\nAI: {predicted_move} ({confidence:.1f}%)\nCorrect: {correct_move}\n({image_source})"
            axes[1, i].set_title(title, color=title_color, fontsize=9)
            axes[1, i].axis('off')
        
        plt.suptitle("Chess AI Predictions: Professional Piece Rendering", fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.show()
    
    def compare_old_vs_new_rendering(self, position_idx=0):
        """Compare old symbol-based vs new professional rendering"""
        print(f"🔍 Comparing rendering methods for position {position_idx}")
        
        data = self.dataset[position_idx]
        fen = data['fen']
        correct_move = data['move_san']
        
        # Get prediction
        predictions = self.predict_with_confidence(data['image'])
        predicted_idx = predictions['top_indices'][0][0].item()
        predicted_move = self.idx_to_move[predicted_idx]
        confidence = predictions['top_probs'][0][0].item() * 100
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # Professional reference
        professional_board = self.create_reference_board_image(fen)
        axes[0].imshow(professional_board)
        axes[0].set_title("Professional Rendering\n(Reference)", fontweight='bold')
        axes[0].axis('off')
        
        # Actual training image
        metadata_item = self.dataset.metadata[position_idx]
        actual_training_image = self.load_actual_training_image(metadata_item['png_file'])
        
        if actual_training_image:
            axes[1].imshow(actual_training_image)
            axes[1].set_title("Training Image\n(What AI Sees)", fontweight='bold')
        else:
            # Show processed tensor
            input_image = data['image'].permute(1, 2, 0)
            mean = torch.tensor([0.485, 0.456, 0.406])
            std = torch.tensor([0.229, 0.224, 0.225])
            input_image = input_image * std + mean
            input_image = torch.clamp(input_image, 0, 1)
            axes[1].imshow(input_image)
            axes[1].set_title("Processed Image\n(Tensor Format)", fontweight='bold')
        axes[1].axis('off')
        
        # Prediction results
        axes[2].text(0.1, 0.8, f"Position: {position_idx}", fontsize=14, fontweight='bold')
        axes[2].text(0.1, 0.7, f"FEN: {fen[:40]}...", fontsize=10)
        axes[2].text(0.1, 0.6, f"Correct Move: {correct_move}", fontsize=12, color='blue')
        axes[2].text(0.1, 0.5, f"AI Prediction: {predicted_move}", fontsize=12, 
                    color='green' if predicted_move == correct_move else 'red')
        axes[2].text(0.1, 0.4, f"Confidence: {confidence:.1f}%", fontsize=12)
        
        # Show top 3 predictions
        axes[2].text(0.1, 0.3, "Top 3 Predictions:", fontsize=11, fontweight='bold')
        for j in range(min(3, len(predictions['top_indices'][0]))):
            move_idx = predictions['top_indices'][0][j].item()
            move = self.idx_to_move[move_idx]
            conf = predictions['top_probs'][0][j].item() * 100
            axes[2].text(0.1, 0.25 - j*0.05, f"{j+1}. {move} ({conf:.1f}%)", fontsize=10)
        
        axes[2].set_xlim(0, 1)
        axes[2].set_ylim(0, 1)
        axes[2].axis('off')
        
        plt.suptitle("Rendering Comparison: Professional Chess Pieces", fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.show()
    
    def analyze_model_confidence(self, num_samples=100):
        """Analyze model confidence with professional rendering"""
        print(f"📊 Analyzing model confidence on {num_samples} professional samples...")
        
        correct_predictions = 0
        confidences = []
        correct_confidences = []
        wrong_confidences = []
        move_diversity = set()
        
        # Sample random positions
        indices = random.sample(range(len(self.dataset)), num_samples)
        
        for idx in indices:
            data = self.dataset[idx]
            image = data['image']
            correct_move = data['move_san']
            
            # Get prediction
            predictions = self.predict_with_confidence(image)
            predicted_idx = predictions['top_indices'][0][0].item()
            predicted_move = self.idx_to_move[predicted_idx]
            confidence = predictions['top_probs'][0][0].item()
            
            confidences.append(confidence)
            move_diversity.add(predicted_move)
            
            if predicted_move == correct_move:
                correct_predictions += 1
                correct_confidences.append(confidence)
            else:
                wrong_confidences.append(confidence)
        
        accuracy = correct_predictions / num_samples * 100
        avg_confidence = np.mean(confidences) * 100
        
        print(f"\n📈 PROFESSIONAL RENDERING ANALYSIS:")
        print(f"  Overall Accuracy: {accuracy:.1f}%")
        print(f"  Average Confidence: {avg_confidence:.1f}%")
        print(f"  Move Diversity: {len(move_diversity)} different moves predicted")
        
        if correct_confidences:
            print(f"  Confidence when correct: {np.mean(correct_confidences)*100:.1f}%")
        if wrong_confidences:
            print(f"  Confidence when wrong: {np.mean(wrong_confidences)*100:.1f}%")
        
        # Enhanced plotting
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 10))
        
        # Confidence distribution
        ax1.hist(confidences, bins=20, alpha=0.7, edgecolor='black', color='skyblue')
        ax1.set_title('Model Confidence Distribution')
        ax1.set_xlabel('Confidence')
        ax1.set_ylabel('Frequency')
        ax1.axvline(np.mean(confidences), color='red', linestyle='--', label=f'Mean: {avg_confidence:.1f}%')
        ax1.legend()
        
        # Correct vs Wrong confidence
        if correct_confidences and wrong_confidences:
            ax2.hist(correct_confidences, bins=15, alpha=0.7, label='Correct', color='green')
            ax2.hist(wrong_confidences, bins=15, alpha=0.7, label='Wrong', color='red')
            ax2.set_title('Confidence by Correctness')
            ax2.set_xlabel('Confidence')
            ax2.set_ylabel('Frequency')
            ax2.legend()
        
        # Accuracy pie chart
        ax3.pie([correct_predictions, num_samples - correct_predictions], 
                labels=['Correct', 'Wrong'], 
                colors=['green', 'red'], 
                autopct='%1.1f%%',
                startangle=90)
        ax3.set_title('Prediction Accuracy')
        
        # Move diversity
        ax4.text(0.1, 0.8, f"Analysis Summary:", fontsize=14, fontweight='bold')
        ax4.text(0.1, 0.7, f"Samples analyzed: {num_samples}", fontsize=12)
        ax4.text(0.1, 0.6, f"Accuracy: {accuracy:.1f}%", fontsize=12)
        ax4.text(0.1, 0.5, f"Avg confidence: {avg_confidence:.1f}%", fontsize=12)
        ax4.text(0.1, 0.4, f"Unique moves: {len(move_diversity)}", fontsize=12)
        ax4.text(0.1, 0.3, f"Rendering: Professional pieces", fontsize=12, color='blue')
        ax4.set_xlim(0, 1)
        ax4.set_ylim(0, 1)
        ax4.axis('off')
        
        plt.suptitle('Professional Chess AI Analysis', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.show()
    
    def show_top_predictions(self, position_idx):
        """Show detailed predictions for a specific position"""
        print(f"🎯 Detailed analysis for position {position_idx} (Professional Rendering)")
        
        data = self.dataset[position_idx]
        image = data['image']
        correct_move = data['move_san']
        fen = data['fen']
        
        # Get predictions
        predictions = self.predict_with_confidence(image)
        
        print(f"\nPosition: {fen}")
        print(f"Correct move: {correct_move}")
        print("\nTop 5 AI predictions:")
        
        for i in range(5):
            move_idx = predictions['top_indices'][0][i].item()
            move = self.idx_to_move[move_idx]
            confidence = predictions['top_probs'][0][i].item() * 100
            
            marker = "✅" if move == correct_move else "  "
            print(f"{marker} {i+1}. {move:8s} ({confidence:5.1f}%)")
        
        # Show professional position
        professional_board = self.create_reference_board_image(fen)
        
        plt.figure(figsize=(10, 8))
        plt.imshow(professional_board)
        plt.title(f"Position {position_idx} - Professional Rendering\nCorrect: {correct_move} | AI Predicted: {self.idx_to_move[predictions['top_indices'][0][0].item()]}")
        plt.axis('off')
        plt.show()

def main():
    """Enhanced visualizer with professional piece rendering"""
    print("👁️  CHESS AI VISUALIZATION - PROFESSIONAL EDITION")
    print("See what your unified chess AI learns with professional pieces!")
    print("=" * 70)
    
    # Check if model exists
    model_path = "models/unified_chess_ai.pth"
    data_dir = "data/training"
    
    if not os.path.exists(model_path):
        print(f"❌ Model file '{model_path}' not found!")
        print("Please run the training script first.")
        
        # Check for checkpoints
        checkpoint_dir = "checkpoints"
        if os.path.exists(checkpoint_dir):
            checkpoints = [f for f in os.listdir(checkpoint_dir) if f.endswith('.pth')]
            if checkpoints:
                print("📁 Found checkpoints:")
                for cp in sorted(checkpoints):
                    print(f"   - checkpoints/{cp}")
                print("💡 You can use a checkpoint by updating the model_path")
        return
    
    if not os.path.exists(data_dir):
        print(f"❌ Data directory '{data_dir}' not found!")
        print("Please run generate_professional_data.py first.")
        return
    
    # Create enhanced visualizer
    visualizer = ChessAIVisualizerProfessional(model_path, data_dir)
    
    print("\n🎨 Creating professional visualizations...")
    
    # Show multiple predictions with professional rendering
    visualizer.visualize_predictions(num_examples=6)
    
    # Compare old vs new rendering
    print("\n🔍 Comparing rendering methods...")
    visualizer.compare_old_vs_new_rendering(position_idx=0)
    
    # Enhanced confidence analysis
    visualizer.analyze_model_confidence(num_samples=50)
    
    # Show detailed analysis for specific positions
    print("\n🎯 Detailed analysis for specific positions:")
    for pos_idx in [0, 10, 50]:
        if pos_idx < len(visualizer.dataset):
            visualizer.show_top_predictions(pos_idx)
    
    print("\n🎉 Professional visualization complete!")
    print("Now you can see exactly what your AI learns with professional chess pieces!")

if __name__ == "__main__":
    main()