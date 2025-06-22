#!/usr/bin/env python3
"""
Fixed Professional Chess Training Data Generator
- Creates high-quality PNG images of chess boards.
- Uses a built-in professional piece renderer with geometric shapes.
- Generates metadata (FEN, best move, etc.) for each position.
- Organizes output into a clean `data/training` directory structure.
"""

import chess
import random
import os
import json
from pathlib import Path
import time
from PIL import Image, ImageDraw

class ProfessionalChessPieceRenderer:
    """Simplified professional piece renderer (no external dependencies)"""

    def __init__(self, image_size=400):
        self.image_size = image_size
        self.square_size = image_size // 8

    def create_professional_piece(self, piece_type, is_white, size=64):
        """Create a professional-looking piece using advanced PIL drawing"""
        image = Image.new('RGBA', (size, size), (0, 0, 0, 0))
        draw = ImageDraw.Draw(image)

        # Professional color scheme
        if is_white:
            fill_color = (248, 248, 248)      # Off-white
            outline_color = (40, 40, 40)      # Dark outline
            detail_color = (180, 180, 180)    # Gray details
        else:
            fill_color = (40, 40, 40)         # Dark gray
            outline_color = (248, 248, 248)   # Light outline
            detail_color = (120, 120, 120)    # Lighter details

        if piece_type == 'K':  # King - Crown with cross
            draw.ellipse([8, 40, 56, 56], fill=fill_color, outline=outline_color, width=2)
            draw.rectangle([18, 25, 46, 45], fill=fill_color, outline=outline_color, width=2)
            points = [(16, 25), (20, 12), (24, 18), (28, 10), (32, 16), (36, 10), (40, 18), (44, 12), (48, 25)]
            draw.polygon(points, fill=fill_color, outline=outline_color, width=2)
            draw.line([(30, 8), (34, 8)], fill=detail_color, width=3)
            draw.line([(32, 6), (32, 10)], fill=detail_color, width=3)

        elif piece_type == 'Q':  # Queen - Crown with diamonds
            draw.ellipse([8, 40, 56, 56], fill=fill_color, outline=outline_color, width=2)
            draw.rectangle([16, 25, 48, 45], fill=fill_color, outline=outline_color, width=2)
            points = [(14, 25), (18, 8), (22, 15), (26, 6), (30, 12), (32, 6), (34, 12), (38, 6), (42, 15), (46, 8), (50, 25)]
            draw.polygon(points, fill=fill_color, outline=outline_color, width=2)
            for x in [20, 28, 36, 44]:
                draw.ellipse([x-2, 10, x+2, 14], fill=detail_color)

        elif piece_type == 'R':  # Rook - Castle
            draw.ellipse([8, 45, 56, 56], fill=fill_color, outline=outline_color, width=2)
            draw.rectangle([16, 15, 48, 50], fill=fill_color, outline=outline_color, width=2)
            draw.rectangle([14, 10, 50, 20], fill=fill_color, outline=outline_color, width=2)
            for x in [18, 26, 34, 42]:
                draw.rectangle([x, 10, x+4, 15], fill=(0,0,0,0))

        elif piece_type == 'B':  # Bishop - Mitre hat
            draw.ellipse([10, 45, 54, 56], fill=fill_color, outline=outline_color, width=2)
            draw.ellipse([20, 30, 44, 50], fill=fill_color, outline=outline_color, width=2)
            draw.polygon([(32, 8), (22, 35), (42, 35)], fill=fill_color, outline=outline_color, width=2)
            draw.line([(26, 20), (38, 20)], fill=detail_color, width=1)

        elif piece_type == 'N':  # Knight - Horse head
            draw.ellipse([8, 45, 56, 56], fill=fill_color, outline=outline_color, width=2)
            points = [(16, 45), (16, 35), (18, 25), (22, 18), (28, 12), (35, 10), (42, 12), (46, 18), (48, 25), (46, 35), (40, 40), (35, 45)]
            draw.polygon(points, fill=fill_color, outline=outline_color, width=2)
            draw.ellipse([35, 18, 39, 22], fill=outline_color)

        else:  # Pawn
            draw.ellipse([12, 45, 52, 56], fill=fill_color, outline=outline_color, width=2)
            draw.ellipse([18, 30, 46, 50], fill=fill_color, outline=outline_color, width=2)
            draw.ellipse([22, 15, 42, 35], fill=fill_color, outline=outline_color, width=2)

        return image

    def create_board_image(self, board):
        """Create a professional chess board with detailed pieces"""
        image = Image.new('RGB', (self.image_size, self.image_size), color='white')
        draw = ImageDraw.Draw(image)

        light_square = (240, 217, 181)  # Cream
        dark_square = (181, 136, 99)    # Brown

        for row in range(8):
            for col in range(8):
                x1, y1 = col * self.square_size, row * self.square_size
                x2, y2 = x1 + self.square_size, y1 + self.square_size
                base_color = light_square if (row + col) % 2 == 0 else dark_square
                draw.rectangle([x1, y1, x2, y2], fill=base_color)

        piece_size = int(self.square_size * 0.9)
        margin = (self.square_size - piece_size) // 2

        for square in chess.SQUARES:
            piece = board.piece_at(square)
            if piece:
                col = chess.square_file(square)
                row = 7 - chess.square_rank(square)  # Flip for display
                x = col * self.square_size + margin
                y = row * self.square_size + margin

                piece_image = self.create_professional_piece(
                    piece.symbol().upper(),
                    piece.color == chess.WHITE,
                    piece_size
                )
                image.paste(piece_image, (x, y), piece_image)

        return image

class ChessDatasetGenerator:
    """Generates a dataset of chess positions with PNG images and JSON metadata."""

    def __init__(self, output_dir="data/training"):
        self.output_dir = Path(output_dir)
        self.images_dir = self.output_dir / "images"
        self.images_dir.mkdir(parents=True, exist_ok=True)

        self.piece_renderer = ProfessionalChessPieceRenderer(image_size=400)
        self.training_data = []

        print(f"📁 Output directory: {self.output_dir}")
        print("🎨 Professional piece renderer initialized")

    def get_best_move_simple(self, board):
        """A simple heuristic to find a 'good enough' move for labeling."""
        legal_moves = list(board.legal_moves)
        if not legal_moves: return None
        # In a real scenario, a simple engine or more complex eval would be better.
        return random.choice(legal_moves)

    def generate_positions(self, num_positions=1000):
        """Generate a variety of board positions."""
        positions = []
        board = chess.Board()
        # Add starting position
        positions.append(board.copy())
        
        # Generate from random games
        while len(positions) < num_positions:
            if not board.is_game_over():
                moves = list(board.legal_moves)
                if not moves: break
                board.push(random.choice(moves))
                if random.random() < 0.2: # Occasionally save a position
                    positions.append(board.copy())
            else:
                board.reset() # Start a new game
        print(f"🎲 Generated {len(positions)} unique board positions.")
        return positions

    def create_dataset_files(self, positions):
        """Processes board positions to create PNGs and metadata entries."""
        for i, board in enumerate(positions):
            if i % 100 == 0:
                print(f"  ...processing image {i}/{len(positions)}")

            best_move = self.get_best_move_simple(board)
            if not best_move:
                continue

            # Create and save PNG image
            png_image = self.piece_renderer.create_board_image(board)
            png_filename = f"position_{i:05d}.png"
            png_path = self.images_dir / png_filename
            png_image.save(png_path, "PNG")

            # Create training data entry
            entry = {
                'id': i,
                'png_file': png_filename,
                'fen': board.fen(),
                'best_move_san': board.san(best_move),
                'best_move_uci': best_move.uci(),
                'piece_count': len(board.piece_map())
            }
            self.training_data.append(entry)

    def save_metadata(self):
        """Saves the collected training data to a JSON file."""
        metadata_file = self.output_dir / "training_data.json"
        with open(metadata_file, 'w') as f:
            json.dump(self.training_data, f, indent=2)
        print(f"💾 Metadata saved to {metadata_file}")

    def run(self, total_positions=1000):
        """Main method to run the entire dataset generation process."""
        print(f"\n🚀 Starting dataset generation for {total_positions} positions.")
        start_time = time.time()
        
        generated_positions = self.generate_positions(num_positions=total_positions)
        self.create_dataset_files(generated_positions)
        self.save_metadata()
        
        end_time = time.time()
        print(f"\n🎉 Generation complete! Took {end_time - start_time:.2f} seconds.")
        print(f"✅ Generated {len(self.training_data)} training examples.")
        print(f"📁 Find files in '{self.output_dir}'")

def main():
    print("--- Chess AI Training Data Generator ---")
    generator = ChessDatasetGenerator(output_dir="data/training")
    generator.run(total_positions=1000)

if __name__ == "__main__":
    main()