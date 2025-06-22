#!/usr/bin/env python3
"""
Chess SVG visualization demonstration
Shows how to create visual board representations - useful for computer vision training data
"""

import chess
import chess.svg
import os

def create_svg_examples():
    """Create SVG examples of different chess positions"""
    print("🎨 CREATING SVG CHESS BOARD EXAMPLES")
    print("=" * 50)
    
    # Create output directory
    output_dir = "chess_boards"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Created directory: {output_dir}")
    
    examples = []
    
    # Starting position
    board1 = chess.Board()
    svg1 = chess.svg.board(board=board1)
    examples.append(("starting_position", svg1, "Starting position"))
    
    # After some moves
    board2 = chess.Board()
    moves = ["e4", "e5", "Nf3", "Nc6", "Bc4", "Bc5"]
    for move in moves:
        board2.push_san(move)
    svg2 = chess.svg.board(board=board2)
    examples.append(("italian_game", svg2, "Italian Game opening"))
    
    # Checkmate position
    board3 = chess.Board()
    scholar_moves = ["e4", "e5", "Bc4", "Nc6", "Qh5", "Nf6", "Qxf7"]
    for move in scholar_moves:
        board3.push_san(move)
    svg3 = chess.svg.board(board=board3)
    examples.append(("scholars_mate", svg3, "Scholar's Mate - Checkmate!"))
    
    # Highlighted squares example
    board4 = chess.Board()
    board4.push_san("e4")
    last_move = board4.peek()
    svg4 = chess.svg.board(
        board=board4,
        arrows=[chess.svg.Arrow(last_move.from_square, last_move.to_square)],
        squares=chess.SquareSet([last_move.from_square, last_move.to_square])
    )
    examples.append(("highlighted_move", svg4, "Board with highlighted last move"))
    
    # Save all examples
    for filename, svg_content, description in examples:
        filepath = os.path.join(output_dir, f"{filename}.svg")
        with open(filepath, "w") as f:
            f.write(svg_content)
        print(f"✅ Created: {filepath} - {description}")
    
    print(f"\n📁 All SVG files saved in '{output_dir}' directory")
    print("You can open these .svg files in a web browser to view the chess boards!")
    
    return examples

def demonstrate_svg_features():
    """Show different SVG customization options"""
    print("\n🔧 SVG CUSTOMIZATION FEATURES")
    print("=" * 50)
    
    board = chess.Board("r1bqkb1r/pppp1ppp/2n2n2/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4")
    
    # Basic board
    print("1. Basic board (no highlighting)")
    
    # Board with arrows
    print("2. Board with arrows showing possible moves")
    
    # Board with highlighted squares
    print("3. Board with highlighted squares")
    
    # Board flipped (black perspective)
    print("4. Board from black's perspective")
    
    # Show the customization options available
    print("\nSVG Customization Options Available:")
    print("  - arrows: Add arrows to show moves or threats")
    print("  - squares: Highlight specific squares")
    print("  - flipped: Show board from black's perspective")
    print("  - coordinates: Show/hide coordinate labels")
    print("  - size: Adjust board size")
    
    # Example with multiple customizations
    output_dir = "chess_boards"
    
    # Arrows showing all legal moves for a piece
    knight_square = chess.F3
    legal_knight_moves = [move for move in board.legal_moves if move.from_square == knight_square]
    arrows = [chess.svg.Arrow(move.from_square, move.to_square) for move in legal_knight_moves]
    
    svg_with_arrows = chess.svg.board(
        board=board,
        arrows=arrows,
        squares=chess.SquareSet([knight_square])
    )
    
    filepath = os.path.join(output_dir, "knight_moves.svg")
    with open(filepath, "w") as f:
        f.write(svg_with_arrows)
    print(f"\n✅ Created example with knight moves: {filepath}")

def show_coordinate_mapping():
    """Show how chess coordinates map to the library"""
    print("\n🗺️  COORDINATE SYSTEM MAPPING")
    print("=" * 50)
    
    print("Chess square names and their numeric values:")
    print("(Useful for computer vision coordinate translation)")
    print()
    
    # Show the mapping
    for rank in range(8, 0, -1):  # 8 to 1
        rank_squares = []
        for file_char in 'abcdefgh':
            square_name = f"{file_char}{rank}"
            square_index = chess.parse_square(square_name)
            rank_squares.append(f"{square_name}({square_index:2d})")
        print(f"Rank {rank}: " + " ".join(rank_squares))
    
    print(f"\nFiles: a-h (0-7), Ranks: 1-8 (0-7)")
    print(f"Square index = file + rank * 8")
    print(f"Example: e4 = file 'e'(4) + rank '4'(3) * 8 = 4 + 24 = 28")

def create_training_data_example():
    """Create examples that could be used for computer vision training"""
    print("\n🤖 COMPUTER VISION TRAINING DATA EXAMPLES")
    print("=" * 50)
    
    output_dir = "chess_boards"
    training_positions = []
    
    # Create various positions that a CV system should learn to recognize
    positions = [
        # Different piece arrangements
        ("starting", chess.Board(), "Standard starting position"),
        
        # Endgame positions
        ("king_pawn_endgame", chess.Board("8/8/8/8/3k4/8/3K1P2/8 w - - 0 1"), "King and pawn endgame"),
        
        # Tactical positions
        ("fork_position", chess.Board("r1bqkb1r/pppp1ppp/2n2n2/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4"), "Knight fork opportunity"),
        
        # Different castling states
        ("after_castling", chess.Board("r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/3P1N2/PPP2PPP/RNBQ1RK1 b kq - 0 5"), "After white castles kingside"),
    ]
    
    for name, board, description in positions:
        # Create multiple views of each position
        
        # Normal view
        svg_normal = chess.svg.board(board=board, coordinates=True)
        filepath_normal = os.path.join(output_dir, f"training_{name}_normal.svg")
        with open(filepath_normal, "w") as f:
            f.write(svg_normal)
        
        # Flipped view (black perspective)
        svg_flipped = chess.svg.board(board=board, flipped=True, coordinates=True)
        filepath_flipped = os.path.join(output_dir, f"training_{name}_flipped.svg")
        with open(filepath_flipped, "w") as f:
            f.write(svg_flipped)
        
        print(f"✅ Created training data: {name} - {description}")
        training_positions.append((name, description, board.fen()))
    
    # Save position data as text file for reference
    with open(os.path.join(output_dir, "training_positions.txt"), "w") as f:
        f.write("Training Position Reference\n")
        f.write("=" * 30 + "\n\n")
        for name, description, fen in training_positions:
            f.write(f"Position: {name}\n")
            f.write(f"Description: {description}\n")
            f.write(f"FEN: {fen}\n")
            f.write("-" * 30 + "\n")
    
    print(f"\n📊 Training position reference saved to: training_positions.txt")

def main():
    """Main function to run all demonstrations"""
    print("🎯 CHESS SVG VISUALIZATION DEMO")
    print("This shows how to create visual chess boards for computer vision training")
    print("=" * 70)
    
    try:
        # Create basic examples
        create_svg_examples()
        
        # Show SVG features
        demonstrate_svg_features()
        
        # Show coordinate mapping
        show_coordinate_mapping()
        
        # Create training data
        create_training_data_example()
        
        print("\n🎉 Demo complete!")
        print("Check the 'chess_boards' directory for all generated SVG files.")
        print("These SVG files can be:")
        print("  - Opened in web browsers to view")
        print("  - Converted to PNG/JPG for computer vision training")
        print("  - Used as reference for board state visualization")
        
    except ImportError as e:
        print(f"Error: {e}")
        print("Make sure you have installed the chess library with: pip install chess")
        print("Note: SVG support is included by default in the chess library")
    except Exception as e:
        print(f"Unexpected error: {e}")

if __name__ == "__main__":
    main()