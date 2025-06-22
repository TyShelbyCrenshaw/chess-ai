#!/usr/bin/env python3
"""
Simple test to verify the coordinate system fix
Run this to check if the coordinate mapping is working correctly
"""

import chess
import numpy as np

def test_chess_coordinate_system():
    """Test and explain the chess coordinate system"""
    print("🔧 CHESS COORDINATE SYSTEM EXPLANATION")
    print("=" * 60)
    
    print("The python-chess library uses this indexing:")
    print("chess.A1 = 0, chess.B1 = 1, ..., chess.H1 = 7")
    print("chess.A2 = 8, chess.B2 = 9, ..., chess.H2 = 15")
    print("...")
    print("chess.A8 = 56, chess.B8 = 57, ..., chess.H8 = 63")
    
    print(f"\nKey squares:")
    print(f"A1 = {chess.A1}, E1 = {chess.E1}, H1 = {chess.H1}")
    print(f"A8 = {chess.A8}, E8 = {chess.E8}, H8 = {chess.H8}")
    
    print(f"\nStarting position pieces:")
    board = chess.Board()
    print(f"A1: {board.piece_at(chess.A1)} (White Rook)")
    print(f"E1: {board.piece_at(chess.E1)} (White King)")
    print(f"A8: {board.piece_at(chess.A8)} (Black Rook)")
    print(f"E8: {board.piece_at(chess.E8)} (Black King)")

def chess_square_to_visual_position(chess_square_index):
    """
    Convert chess.SQUARES index to visual 8x8 grid position
    
    chess.SQUARES goes: A1=0, B1=1, ..., H1=7, A2=8, ..., H8=63
    Visual grid needs: row 0 = rank 8, row 7 = rank 1 (flipped vertically)
    """
    file_idx = chess_square_index % 8  # 0-7 (a-h)
    rank_idx = chess_square_index // 8  # 0-7 (1-8)
    
    # Convert to visual coordinates (flip vertically)
    visual_row = 7 - rank_idx  # rank 8 -> row 0, rank 1 -> row 7
    visual_col = file_idx      # file a -> col 0, file h -> col 7
    
    return visual_row, visual_col

def visual_position_to_chess_square(visual_row, visual_col):
    """
    Convert visual 8x8 grid position to chess.SQUARES index
    """
    rank_idx = 7 - visual_row  # row 0 -> rank 8, row 7 -> rank 1
    file_idx = visual_col      # col 0 -> file a, col 7 -> file h
    
    chess_square_index = rank_idx * 8 + file_idx
    return chess_square_index

def test_coordinate_conversion():
    """Test the coordinate conversion functions"""
    print("\n🧪 TESTING COORDINATE CONVERSION")
    print("=" * 60)
    
    # Test key squares
    test_squares = [
        (chess.A1, "A1"),
        (chess.E1, "E1"), 
        (chess.H1, "H1"),
        (chess.A8, "A8"),
        (chess.E8, "E8"),
        (chess.H8, "H8")
    ]
    
    print("Chess Square -> Visual Position -> Back to Chess Square")
    print("-" * 60)
    
    all_correct = True
    for chess_sq, name in test_squares:
        visual_row, visual_col = chess_square_to_visual_position(chess_sq)
        back_to_chess = visual_position_to_chess_square(visual_row, visual_col)
        
        correct = (back_to_chess == chess_sq)
        all_correct = all_correct and correct
        
        status = "✅" if correct else "❌"
        print(f"{status} {name:3s} (idx={chess_sq:2d}) -> visual[{visual_row},{visual_col}] -> back to {back_to_chess:2d}")
    
    return all_correct

def create_visual_board_from_fen(fen):
    """Create a visual 8x8 representation from FEN"""
    board = chess.Board(fen)
    visual_board = [['.' for _ in range(8)] for _ in range(8)]
    
    # Fill the visual board
    for chess_square_idx in range(64):
        piece = board.piece_at(chess_square_idx)
        visual_row, visual_col = chess_square_to_visual_position(chess_square_idx)
        
        if piece:
            visual_board[visual_row][visual_col] = str(piece)
    
    return visual_board

def print_visual_board(visual_board):
    """Print the visual board with proper labels"""
    print("   a b c d e f g h")
    print("  " + "-" * 17)
    for row_idx, row in enumerate(visual_board):
        rank = 8 - row_idx
        print(f"{rank} |{' '.join(row)}| {rank}")
    print("  " + "-" * 17)
    print("   a b c d e f g h")

def test_visual_board_creation():
    """Test creating a visual board from FEN"""
    print("\n📋 TESTING VISUAL BOARD CREATION")
    print("=" * 60)
    
    starting_fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    visual_board = create_visual_board_from_fen(starting_fen)
    
    print("Starting position (should show correct piece placement):")
    print_visual_board(visual_board)
    
    # Check key squares
    expected_pieces = {
        (7, 0): 'R',  # A1 -> White Rook
        (7, 4): 'K',  # E1 -> White King
        (0, 0): 'r',  # A8 -> Black Rook
        (0, 4): 'k',  # E8 -> Black King
    }
    
    print("\nVerifying key pieces:")
    all_correct = True
    for (row, col), expected in expected_pieces.items():
        actual = visual_board[row][col]
        correct = (actual == expected)
        all_correct = all_correct and correct
        
        rank = 8 - row
        file = chr(ord('a') + col)
        status = "✅" if correct else "❌"
        print(f"{status} {file}{rank}: expected '{expected}', got '{actual}'")
    
    return all_correct

def main():
    """Run all tests"""
    print("🚀 CHESS COORDINATE SYSTEM DIAGNOSTIC")
    print("=" * 70)
    
    # Test 1: Basic coordinate system understanding
    test_chess_coordinate_system()
    
    # Test 2: Coordinate conversion functions
    conversion_ok = test_coordinate_conversion()
    
    # Test 3: Visual board creation
    visual_ok = test_visual_board_creation()
    
    # Summary
    print("\n📊 TEST SUMMARY")
    print("=" * 30)
    if conversion_ok and visual_ok:
        print("✅ ALL TESTS PASSED!")
        print("The coordinate system fix should work correctly.")
        print("\nNext steps:")
        print("1. Update your PieceDetectionDataset with the fixed coordinate mapping")
        print("2. Retrain or re-evaluate your model")
        print("3. The visualization should now show correct piece positions")
    else:
        print("❌ SOME TESTS FAILED!")
        print("The coordinate system fix needs more work.")
        
        if not conversion_ok:
            print("- Coordinate conversion functions are incorrect")
        if not visual_ok:
            print("- Visual board creation is incorrect")

if __name__ == "__main__":
    main()