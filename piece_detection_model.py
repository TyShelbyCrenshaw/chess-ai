#!/usr/bin/env python3
"""
Chess Piece Detection Model and Trainer (V2 - Advanced)
- Implements a deeper, ResNet-style architecture for better feature extraction.
- Uses Batch Normalization and Weight Decay for regularization to combat overfitting.
- Includes a Learning Rate Scheduler for more stable training.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from PIL import Image
import json
import os
from pathlib import Path
import chess

class TransformedSubset(Dataset):
    def __init__(self, subset, transform):
        self.subset = subset
        self.transform = transform
    def __getitem__(self, index):
        data_dict = self.subset.dataset[self.subset.indices[index]]
        png_path = self.subset.dataset.data_dir / "images" / data_dict['png_file']
        image = Image.open(png_path).convert('RGB')
        data_dict['image'] = self.transform(image)
        return data_dict
    def __len__(self):
        return len(self.subset)

class PieceDetectionDataset(Dataset):
    def __init__(self, data_dir, metadata_file, transform=None):
        self.data_dir = Path(data_dir)
        self.transform = transform
        with open(metadata_file, 'r') as f:
            self.metadata = json.load(f)
        self.create_piece_vocabulary()
        # This print is now in main to avoid duplication
    def create_piece_vocabulary(self):
        pieces = ['empty', 'wP', 'wN', 'wB', 'wR', 'wQ', 'wK', 'bP', 'bN', 'bB', 'bR', 'bQ', 'bK']
        self.piece_to_idx = {piece: i for i, piece in enumerate(pieces)}
        self.idx_to_piece = {i: piece for piece, i in self.piece_to_idx.items()}
    def fen_to_piece_positions(self, fen):
        board = chess.Board(fen)
        piece_indices = []
        for square in chess.SQUARES:
            piece = board.piece_at(square)
            if piece is None: piece_code = 'empty'
            else: piece_code = f"{'w' if piece.color else 'b'}{piece.symbol().upper()}"
            piece_indices.append(self.piece_to_idx[piece_code])
        return piece_indices
    def __len__(self): return len(self.metadata)
    def __getitem__(self, idx):
        item = self.metadata[idx]
        return {'png_file': item['png_file'], 'piece_positions': torch.tensor(self.fen_to_piece_positions(item['fen']), dtype=torch.long), 'fen': item['fen']}


# --- TACTIC 1 & 2: A BETTER MODEL ARCHITECTURE ---

class ResidualBlock(nn.Module):
    """A ResNet-style block with two convolutional layers and a skip connection."""
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        # Shortcut connection to match dimensions if necessary
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out += self.shortcut(identity) # The "residual" connection
        out = self.relu(out)
        return out

class ChessPieceDetectionModel(nn.Module):
    """
    A deeper, ResNet-style CNN for piece detection.
    - Uses ResidualBlocks for stable training of a deeper network.
    - Uses BatchNorm for regularization and stability.
    """
    def __init__(self, num_pieces=13):
        super().__init__()
        self.in_channels = 64
        # Initial convolution
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # Residual layers
        self.layer1 = self._make_layer(ResidualBlock, 64, 2, stride=1)
        self.layer2 = self._make_layer(ResidualBlock, 128, 2, stride=2)
        self.layer3 = self._make_layer(ResidualBlock, 256, 2, stride=2)
        
        # Final layers
        self.adaptive_pool = nn.AdaptiveAvgPool2d((8, 8))
        self.classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_pieces)
        )

    def _make_layer(self, block, out_channels, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(block(self.in_channels, out_channels, s))
            self.in_channels = out_channels
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.adaptive_pool(x)
        x = x.view(x.size(0), 256, 64).transpose(1, 2)
        logits = self.classifier(x)
        return logits

class PieceDetectionTrainer:
    """Handles the training and validation loop for the detection model."""
    def __init__(self, model, optimizer, scheduler, train_loader, val_loader, device, class_weights=None):
        self.model = model.to(device)
        self.optimizer = optimizer
        self.scheduler = scheduler # Tactic 3: Store the scheduler
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.criterion = nn.CrossEntropyLoss(weight=class_weights)
        self.history = {'train_loss': [], 'val_loss': [], 'val_acc': []}
        self.current_epoch = 0

    def train_epoch(self):
        self.model.train()
        total_loss = 0
        for batch in self.train_loader:
            images = batch['image'].to(self.device)
            targets = batch['piece_positions'].to(self.device)
            outputs = self.model(images)
            loss = self.criterion(outputs.view(-1, outputs.size(-1)), targets.view(-1))
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            total_loss += loss.item()
        return total_loss / len(self.train_loader)

    def validate(self):
        # (This method is unchanged)
        self.model.eval()
        total_loss, correct_squares, total_squares = 0, 0, 0
        with torch.no_grad():
            for batch in self.val_loader:
                images = batch['image'].to(self.device)
                targets = batch['piece_positions'].to(self.device)
                outputs = self.model(images)
                loss = self.criterion(outputs.view(-1, outputs.size(-1)), targets.view(-1))
                total_loss += loss.item()
                predicted = torch.argmax(outputs, dim=2)
                correct_squares += (predicted == targets).sum().item()
                total_squares += targets.numel()
        accuracy = 100 * correct_squares / total_squares
        avg_loss = total_loss / len(self.val_loader)
        return avg_loss, accuracy

    def train(self, num_epochs=10, start_epoch=0):
        print(f"🚀 Starting training for {num_epochs} epochs on {self.device}...")
        for epoch in range(start_epoch, start_epoch + num_epochs):
            self.current_epoch = epoch + 1
            train_loss = self.train_epoch()
            val_loss, val_acc = self.validate()
            
            # Tactic 3: Step the scheduler
            self.scheduler.step(val_loss)

            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            
            # Print current learning rate
            current_lr = self.optimizer.param_groups[0]['lr']
            print(f"Epoch {self.current_epoch}/{start_epoch + num_epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}% | LR: {current_lr:.1e}")
        print("🎉 Training complete!")

def create_loaders(data_dir, batch_size=32, val_split=0.2):
    train_transform=transforms.Compose([transforms.Resize((236,236)),transforms.RandomCrop((224,224)),transforms.ColorJitter(brightness=0.2,contrast=0.2),transforms.ToTensor(),transforms.Normalize(mean=[0.485,0.456,0.406],std=[0.229,0.224,0.225])])
    val_transform=transforms.Compose([transforms.Resize((224,224)),transforms.ToTensor(),transforms.Normalize(mean=[0.485,0.456,0.406],std=[0.229,0.224,0.225])])
    full_dataset=PieceDetectionDataset(data_dir,os.path.join(data_dir,'training_data.json'),transform=None)
    train_size=int((1-val_split)*len(full_dataset))
    val_size=len(full_dataset)-train_size
    train_subset,val_subset=torch.utils.data.random_split(full_dataset,[train_size,val_size])
    train_dataset_transformed=TransformedSubset(train_subset,train_transform)
    val_dataset_transformed=TransformedSubset(val_subset,val_transform)
    num_workers=2 if 'linux' in __import__('sys').platform else 0
    train_loader=DataLoader(train_dataset_transformed,batch_size=batch_size,shuffle=True,num_workers=num_workers)
    val_loader=DataLoader(val_dataset_transformed,batch_size=batch_size,shuffle=False,num_workers=num_workers)
    return train_loader,val_loader,full_dataset


def main():
    """Main function to orchestrate the training process."""
    print("--- Chess Piece Detection Model Training (V2) ---")
    data_dir, model_dir = "data/training", Path("models")
    model_dir.mkdir(exist_ok=True)
    model_path = model_dir / "piece_detection_model.pth"
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    clean_dataset = PieceDetectionDataset(data_dir, os.path.join(data_dir, 'training_data.json'), transform=None)
    print(f"📊 Loaded {len(clean_dataset)} chess positions.")
    print(f"🎯 Piece vocabulary size: {len(clean_dataset.piece_to_idx)} (12 pieces + 1 empty)")
    num_pieces = len(clean_dataset.piece_to_idx)

    print("⚖️ Calculating class weights...")
    class_counts = torch.zeros(num_pieces, dtype=torch.float)
    for i in range(len(clean_dataset)):
        item = clean_dataset.metadata[i]
        positions = torch.tensor(clean_dataset.fen_to_piece_positions(item['fen']))
        class_counts += torch.bincount(positions, minlength=num_pieces)
    class_weights = 1.0 / (class_counts + 1e-6)
    class_weights = class_weights / class_weights.sum() * num_pieces
    class_weights = class_weights.to(device)
    print("✅ Class weights calculated.")
    
    train_loader, val_loader, _ = create_loaders(data_dir)

    # Use the new, deeper model
    model = ChessPieceDetectionModel(num_pieces=num_pieces)
    
    # Tactic 2: Add weight_decay to the optimizer
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
    
    # Tactic 3: Create the learning rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=5, verbose=True)

    model.to(device)
    
    start_epoch = 0
    if os.path.exists(model_path):
        response = input(f"🔄 Found existing model. Continue training? (y/n): ").lower()
        if response == 'y':
            print("📦 Loading existing model state...")
            checkpoint = torch.load(model_path, map_location=device)
            # Add strict=False to handle loading if model architecture changed
            model.load_state_dict(checkpoint['model_state_dict'], strict=False)
            if 'optimizer_state_dict' in checkpoint:
                optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            if 'scheduler_state_dict' in checkpoint:
                 scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            start_epoch = checkpoint.get('epoch', 0)
            print(f"✅ Model loaded. Resuming from epoch {start_epoch + 1}.")
        else:
            print("🗑️ Starting fresh training with new architecture. Old model will be overwritten.")
    else:
        print("🆕 No existing model found. Starting fresh training.")

    epochs_to_train = int(input(f"🚀 How many epochs to train? (starts from epoch {start_epoch + 1}): "))
    
    # Pass the scheduler to the trainer
    trainer = PieceDetectionTrainer(model, optimizer, scheduler, train_loader, val_loader, device, class_weights)
    trainer.train(num_epochs=epochs_to_train, start_epoch=start_epoch)

    print(f"💾 Saving model to {model_path}")
    torch.save({
        'epoch': trainer.current_epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(), # Save the scheduler state too!
        'piece_to_idx': clean_dataset.piece_to_idx,
        'idx_to_piece': clean_dataset.idx_to_piece,
        'num_pieces': num_pieces,
        'training_history': trainer.history,
    }, model_path)
    print("✅ Model saved successfully.")

if __name__ == "__main__":
    main()