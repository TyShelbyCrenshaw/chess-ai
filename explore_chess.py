#!/usr/bin/env python3
"""
Simple exploration of the python-chess library
Let's understand what we downloaded and what it can do
"""

import chess

def explore_basic_concepts():
    """Let's understand the basic chess concepts"""
    print("🔍 EXPLORING BASIC CHESS CONCEPTS")
    print("=" * 50)
    
    # Create a chess board
    board = chess.Board()
    
    print("1. What is a chess board?")
    print("A chess board is represented as text like this:")
    print(board)
    print()
    
    print("2. What does this text mean?")
    print("Each letter represents a piece:")
    print("  K/k = King (white/black)")
    print("  Q/q = Queen (white/black)")  
    print("  R/r = Rook (white/black)")
    print("  B/b = Bishop (white/black)")
    print("  N/n = Knight (white/black)")
    print("  P/p = Pawn (white/black)")
    print("  . = Empty square")
    print()
    
    print("3. What are legal moves?")
    print("Legal moves are all the moves you can make right now:")
    legal_moves = list(board.legal_moves)
    print(f"From starting position, there are {len(legal_moves)} legal moves")
    
    # Show first few in human-readable format
    print("First 5 moves in human notation:")
    for i, move in enumerate(legal_moves[:5]):
        human_move = board.san(move)  # Standard Algebraic Notation
        print(f"  {human_move}")
    print()

def explore_making_moves():
    """Let's see how to make moves"""
    print("🎯 EXPLORING HOW TO MAKE MOVES")
    print("=" * 50)
    
    board = chess.Board()
    
    print("Starting position:")
    print(board)
    print()
    
    print("Let's make the move e4 (pawn to e4):")
    board.push_san("e4")  # Make the move
    print(board)
    print()
    
    print("Now let's make e5 for black:")
    board.push_san("e5")
    print(board)
    print()
    
    print("Notice how the board changed!")
    print("- White pawn moved from e2 to e4")
    print("- Black pawn moved from e7 to e5")
    print("- The turn switched (now it's white's turn again)")

def explore_board_information():
    """Let's see what information we can get from the board"""
    print("📊 EXPLORING BOARD INFORMATION")
    print("=" * 50)
    
    board = chess.Board()
    board.push_san("e4")
    board.push_san("e5")
    board.push_san("Nf3")  # Knight to f3
    
    print("Current position:")
    print(board)
    print()
    
    print("Information we can get:")
    print(f"  Whose turn? {'White' if board.turn else 'Black'}")
    print(f"  Is anyone in check? {board.is_check()}")
    print(f"  Is game over? {board.is_game_over()}")
    print(f"  How many moves made? {len(board.move_stack)}")
    
    print()
    print("What piece is at each square?")
    # Check a few specific squares
    squares_to_check = [
        ('e4', chess.E4),
        ('e5', chess.E5), 
        ('f3', chess.F3),
        ('e1', chess.E1),  # White king
        ('d1', chess.D1),  # White queen
    ]
    
    for square_name, square_number in squares_to_check:
        piece = board.piece_at(square_number)
        if piece:
            piece_names = {1: "pawn", 2: "knight", 3: "bishop", 4: "rook", 5: "queen", 6: "king"}
            piece_name = piece_names.get(piece.piece_type, "unknown")
            print(f"  {square_name}: {piece} ({piece_name})")
        else:
            print(f"  {square_name}: empty")

def explore_why_this_matters_for_cv():
    """Explain why understanding this helps with computer vision"""
    print("🤖 WHY THIS MATTERS FOR COMPUTER VISION")
    print("=" * 50)
    
    print("When we build our computer vision chess system:")
    print()
    
    print("1. CAMERA INPUT")
    print("   - Camera sees: Physical chess board")
    print("   - We need to: Convert image to chess.Board() object")
    print()
    
    print("2. UNDERSTANDING POSITION") 
    print("   - Computer vision detects: 'There's a white pawn on e4'")
    print("   - Chess library tells us: 'That move is legal/illegal'")
    print()
    
    print("3. MAKING MOVES")
    print("   - Chess engine decides: 'Best move is Nf3'")
    print("   - We need to: Move cursor to pick up knight and place on f3")
    print()
    
    print("4. TRACKING GAME STATE")
    print("   - After each move: Check if game is over, whose turn, etc.")
    print("   - This prevents illegal moves and knows when game ends")
    print()
    
    print("The chess library handles ALL the chess rules for us!")
    print("We just need to:")
    print("  ✅ Convert camera input to board position")
    print("  ✅ Let chess engine suggest moves") 
    print("  ✅ Convert engine moves to cursor actions")

def quick_interactive_test():
    """Quick test to see the library in action"""
    print("🎮 QUICK INTERACTIVE TEST")
    print("=" * 50)
    print("Let's play a few moves to see how it works")
    print("(This simulates what our CV system will do)")
    print()
    
    board = chess.Board()
    
    # Simulate a short game
    moves = ["e4", "e5", "Nf3", "Nc6", "Bc4"]
    
    for i, move in enumerate(moves):
        print(f"Move {i+1}: {move}")
        board.push_san(move)
        print(board)
        print(f"Legal moves now: {len(list(board.legal_moves))}")
        print()
    
    print("This is exactly what will happen when:")
    print("1. Camera detects a move was made")
    print("2. We update the board position")  
    print("3. Chess engine calculates response")
    print("4. We execute the response move")

def main():
    """Run all explorations"""
    print("🏆 EXPLORING THE PYTHON-CHESS LIBRARY")
    print("Let's understand what we downloaded and how it works!")
    print("=" * 60)
    print()
    
    explore_basic_concepts()
    print("\n")
    
    explore_making_moves()
    print("\n")
    
    explore_board_information()
    print("\n")
    
    explore_why_this_matters_for_cv()
    print("\n")
    
    quick_interactive_test()
    
    print("🎉 EXPLORATION COMPLETE!")
    print()
    print("Now you understand:")
    print("✅ What the chess library does")
    print("✅ How to represent board positions") 
    print("✅ How to make and validate moves")
    print("✅ Why this is perfect for our CV project")
    print()
    print("Next steps: Create visual boards and start CV planning!")

if __name__ == "__main__":
    main()