#!/usr/bin/env python3
"""
Organized Chess AI Training
Clean version that saves everything in proper folders
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from PIL import Image, ImageDraw
import json
import os
import hashlib
from pathlib import Path
import chess
import chess.svg
import io
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

# Create organized directory structure
def create_project_structure():
    """Create clean folder structure for the project"""
    folders = [
        "models",           # Trained models
        "data/training",    # Training data
        "data/svgs",       # SVG files
        "outputs/plots",   # Training plots and visualizations
        "outputs/logs",    # Training logs
        "checkpoints"      # Model checkpoints during training
    ]
    
    for folder in folders:
        Path(folder).mkdir(parents=True, exist_ok=True)
    
    print("📁 Created organized folder structure:")
    for folder in folders:
        print(f"   ✅ {folder}/")

class ChessDataset(Dataset):
    """Dataset for loading chess positions and moves"""
    
    def __init__(self, data_dir, metadata_file, transform=None):
        self.data_dir = Path(data_dir)
        self.transform = transform
        
        # Load metadata
        with open(metadata_file, 'r') as f:
            self.metadata = json.load(f)
        
        # Create move vocabulary
        self.create_move_vocabulary()
        
        print(f"📊 Loaded {len(self.metadata)} chess positions")
        print(f"🎯 Move vocabulary size: {len(self.move_to_idx)}")
    
    def create_move_vocabulary(self):
        """Create vocabulary of all possible chess moves"""
        moves = set()
        
        # Collect all moves from our dataset
        for item in self.metadata:
            moves.add(item['best_move_san'])
        
        # Add common chess moves to ensure good coverage
        common_moves = [
            'e4', 'e5', 'd4', 'd5', 'Nf3', 'Nc3', 'Nf6', 'Nc6',
            'Bc4', 'Bb5', 'Be2', 'Bd3', 'O-O', 'O-O-O',
            'Qd1', 'Qe2', 'Qf3', 'Qh5', 'Kh1', 'Kg1'
        ]
        moves.update(common_moves)
        
        # Create mappings
        self.move_to_idx = {move: idx for idx, move in enumerate(sorted(moves))}
        self.idx_to_move = {idx: move for move, idx in self.move_to_idx.items()}
        
        # Add unknown token
        self.move_to_idx['<UNK>'] = len(self.move_to_idx)
        self.idx_to_move[len(self.idx_to_move)] = '<UNK>'
    
    def create_fallback_image(self):
        """Create fallback image if PNG loading fails"""
        image = Image.new('RGB', (400, 400), color='white')
        draw = ImageDraw.Draw(image)
        
        square_size = 400 // 8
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
    
    def __len__(self):
        return len(self.metadata)
    
    def __getitem__(self, idx):
        item = self.metadata[idx]
        
        # Load PNG image directly (no more SVG conversion!)
        png_path = self.data_dir / "images" / item['png_file']
        
        try:
            image = Image.open(png_path).convert('RGB')
        except Exception as e:
            print(f"Error loading {png_path}: {e}")
            # Create fallback image
            image = self.create_fallback_image()
        
        # Apply transforms
        if self.transform:
            image = self.transform(image)
        
        # Get move index
        move_san = item['best_move_san']
        move_idx = self.move_to_idx.get(move_san, self.move_to_idx['<UNK>'])
        
        return {
            'image': image,
            'move_idx': torch.tensor(move_idx, dtype=torch.long),
            'move_san': move_san,
            'fen': item['fen'],
            'game_phase': item['game_phase']
        }

class ChessVisionEncoder(nn.Module):
    """Vision encoder for chess board images"""
    
    def __init__(self, input_channels=3):
        super(ChessVisionEncoder, self).__init__()
        
        self.conv_layers = nn.Sequential(
            # First conv block
            nn.Conv2d(input_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 224x224 -> 112x112
            
            # Second conv block
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 112x112 -> 56x56
            
            # Third conv block
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 56x56 -> 28x28
            
            # Fourth conv block
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((8, 8))  # -> 8x8 (chess board size!)
        )
        
        self.feature_dim = 256 * 8 * 8
    
    def forward(self, x):
        features = self.conv_layers(x)
        return features.view(features.size(0), -1)

class ChessStrategyReasoner(nn.Module):
    """Strategic reasoning component - the 'thinking' part"""
    
    def __init__(self, input_dim, hidden_dim=512, num_layers=4):
        super(ChessStrategyReasoner, self).__init__()
        
        self.input_projection = nn.Linear(input_dim, hidden_dim)
        
        self.reasoning_layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(0.1),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(0.1)
            ) for _ in range(num_layers)
        ])
        
        self.layer_norms = nn.ModuleList([
            nn.LayerNorm(hidden_dim) for _ in range(num_layers)
        ])
        
        self.output_dim = hidden_dim
    
    def forward(self, visual_features):
        x = self.input_projection(visual_features)
        
        for reasoning_layer, layer_norm in zip(self.reasoning_layers, self.layer_norms):
            residual = x
            x = reasoning_layer(x)
            x = layer_norm(x + residual)
        
        return x

class ChessMoveDecoder(nn.Module):
    """Decoder that outputs chess moves"""
    
    def __init__(self, input_dim, num_moves):
        super(ChessMoveDecoder, self).__init__()
        
        self.decoder = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, num_moves)
        )
    
    def forward(self, strategic_features):
        return self.decoder(strategic_features)

class UnifiedChessAI(nn.Module):
    """Complete unified chess AI model"""
    
    def __init__(self, num_moves, vision_input_channels=3):
        super(UnifiedChessAI, self).__init__()
        
        self.vision_encoder = ChessVisionEncoder(vision_input_channels)
        self.strategy_reasoner = ChessStrategyReasoner(
            input_dim=self.vision_encoder.feature_dim,
            hidden_dim=512,
            num_layers=4
        )
        self.move_decoder = ChessMoveDecoder(
            input_dim=self.strategy_reasoner.output_dim,
            num_moves=num_moves
        )
    
    def forward(self, images):
        visual_features = self.vision_encoder(images)
        strategic_features = self.strategy_reasoner(visual_features)
        move_logits = self.move_decoder(strategic_features)
        return move_logits

class ChessTrainer:
    """Training class for the unified chess AI"""
    
    def __init__(self, model, train_loader, val_loader, device='cpu'):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        
        self.optimizer = optim.Adam(model.parameters(), lr=0.001)
        self.criterion = nn.CrossEntropyLoss()
        
        self.train_losses = []
        self.val_losses = []
        self.val_accuracies = []
    
    def train_epoch(self):
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        num_batches = 0
        
        for batch in self.train_loader:
            images = batch['image'].to(self.device)
            targets = batch['move_idx'].to(self.device)
            
            outputs = self.model(images)
            loss = self.criterion(outputs, targets)
            
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
        
        return total_loss / num_batches
    
    def validate(self):
        """Validate the model"""
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for batch in self.val_loader:
                images = batch['image'].to(self.device)
                targets = batch['move_idx'].to(self.device)
                
                outputs = self.model(images)
                loss = self.criterion(outputs, targets)
                
                total_loss += loss.item()
                
                _, predicted = torch.max(outputs.data, 1)
                total += targets.size(0)
                correct += (predicted == targets).sum().item()
        
        avg_loss = total_loss / len(self.val_loader)
        accuracy = 100 * correct / total
        
        return avg_loss, accuracy
    
    def save_checkpoint(self, epoch, filepath):
        """Save training checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'val_accuracies': self.val_accuracies
        }
        torch.save(checkpoint, filepath)
        print(f"  💾 Checkpoint saved: {filepath}")
    
    def train(self, num_epochs=3):
        """Train the model"""
        print(f"🚀 Starting training for {num_epochs} epochs")
        print(f"📱 Device: {self.device}")
        print("=" * 50)
        
        for epoch in range(num_epochs):
            train_loss = self.train_epoch()
            val_loss, val_accuracy = self.validate()
            
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.val_accuracies.append(val_accuracy)
            
            print(f"Epoch {epoch+1}/{num_epochs}:")
            print(f"  Train Loss: {train_loss:.4f}")
            print(f"  Val Loss: {val_loss:.4f}")
            print(f"  Val Accuracy: {val_accuracy:.2f}%")
            
            # Save checkpoint after each epoch
            checkpoint_path = f"checkpoints/checkpoint_epoch_{epoch+1}.pth"
            self.save_checkpoint(epoch+1, checkpoint_path)
            print()
        
        print("🎉 Training complete!")
        self.plot_training_history()
    
    def plot_training_history(self):
        """Plot training progress and save to outputs folder"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        
        # Plot losses
        ax1.plot(self.train_losses, label='Train Loss')
        ax1.plot(self.val_losses, label='Val Loss')
        ax1.set_title('Training and Validation Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        
        # Plot accuracy
        ax2.plot(self.val_accuracies, label='Val Accuracy')
        ax2.set_title('Validation Accuracy')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy (%)')
        ax2.legend()
        
        plt.tight_layout()
        
        # Save plot
        plot_path = "outputs/plots/training_history.png"
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        print(f"📊 Training plot saved: {plot_path}")
        
        plt.show()

def create_data_loaders(data_dir, batch_size=8, val_split=0.2):
    """Create training and validation data loaders"""
    
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    dataset = ChessDataset(
        data_dir=data_dir,
        metadata_file=os.path.join(data_dir, 'training_data.json'),
        transform=transform
    )
    
    train_size = int((1 - val_split) * len(dataset))
    val_size = len(dataset) - train_size
    
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size]
    )
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True,
        num_workers=2 if torch.cuda.is_available() else 0
    )
    
    val_loader = DataLoader(
        val_dataset, 
        batch_size=batch_size, 
        shuffle=False,
        num_workers=2 if torch.cuda.is_available() else 0
    )
    
    return train_loader, val_loader, dataset

def main():
    """Main training function with organized file structure"""
    print("🏆 UNIFIED CHESS AI TRAINING (ORGANIZED)")
    print("Building a neural network that sees and plays chess!")
    print("=" * 60)
    
    # Create organized folder structure
    create_project_structure()
    print()
    
    # Check for GPU
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🖥️  Using device: {device}")
    
    # Create data loaders
    data_dir = "data/training"  # Updated path
    train_loader, val_loader, dataset = create_data_loaders(
        data_dir=data_dir,
        batch_size=8,
        val_split=0.2
    )
    
    print(f"📊 Training samples: {len(train_loader.dataset)}")
    print(f"📊 Validation samples: {len(val_loader.dataset)}")
    
    # Create model
    num_moves = len(dataset.move_to_idx)
    model = UnifiedChessAI(num_moves=num_moves)
    
    print(f"🧠 Model created with {sum(p.numel() for p in model.parameters())} parameters")
    print(f"🎯 Can predict {num_moves} different moves")
    
    # Create trainer
    trainer = ChessTrainer(model, train_loader, val_loader, device)
    
    # Train the model
    trainer.train(num_epochs=3)
    
    # Save the final trained model
    print("💾 Saving final model...")
    model_path = "models/unified_chess_ai.pth"
    
    try:
        torch.save({
            'model_state_dict': model.state_dict(),
            'move_to_idx': dataset.move_to_idx,
            'idx_to_move': dataset.idx_to_move,
            'num_moves': num_moves,
            'training_history': {
                'train_losses': trainer.train_losses,
                'val_losses': trainer.val_losses,
                'val_accuracies': trainer.val_accuracies
            }
        }, model_path)
        print(f"✅ Final model saved: {model_path}")
    except Exception as e:
        print(f"❌ Error saving model: {e}")
    
    # Save training log
    log_path = "outputs/logs/training_log.json"
    training_log = {
        'device': str(device),
        'num_epochs': 3,
        'num_parameters': sum(p.numel() for p in model.parameters()),
        'vocab_size': num_moves,
        'final_accuracy': trainer.val_accuracies[-1] if trainer.val_accuracies else 0,
        'train_losses': trainer.train_losses,
        'val_losses': trainer.val_losses,
        'val_accuracies': trainer.val_accuracies
    }
    
    with open(log_path, 'w') as f:
        json.dump(training_log, f, indent=2)
    print(f"📝 Training log saved: {log_path}")
    
    print("\n🎉 Unified Chess AI training complete!")
    print("🔍 Next: Update your training data to use the new folder structure")
    print("📁 All files are now organized in clean folders!")

if __name__ == "__main__":
    main()