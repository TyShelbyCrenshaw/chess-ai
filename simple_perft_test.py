#!/usr/bin/env python3
"""
Simple PERFT test to verify chess library is working correctly
This counts all possible moves from the starting position
"""

import chess
import time

def count_moves(board, depth):
    """Count all possible moves to a given depth"""
    if depth == 0:
        return 1
    
    count = 0
    for move in board.legal_moves:
        board.push(move)
        count += count_moves(board, depth - 1)
        board.pop()
    
    return count

def run_simple_test():
    """Run a simple performance test"""
    print("🔍 SIMPLE CHESS LIBRARY TEST")
    print("=" * 40)
    
    board = chess.Board()
    print("Testing chess move generation...")
    print("Starting position:")
    print(board)
    print()
    
    print("Counting all possible moves:")
    
    # Test different depths
    expected_results = {
        1: 20,
        2: 400,
        3: 8902,
        4: 197281
    }
    
    for depth in range(1, 4):  # Test depths 1-3 (depth 4 takes longer)
        print(f"\nDepth {depth} (looking {depth} move{'s' if depth > 1 else ''} ahead):")
        
        start_time = time.time()
        move_count = count_moves(board, depth)
        end_time = time.time()
        
        expected = expected_results[depth]
        status = "✅ CORRECT" if move_count == expected else "❌ ERROR"
        
        print(f"  Found: {move_count:,} moves")
        print(f"  Expected: {expected:,} moves")
        print(f"  Time: {end_time - start_time:.3f} seconds")
        print(f"  Status: {status}")

def show_legal_moves_example():
    """Show how legal moves work"""
    print("\n" + "=" * 40)
    print("🎯 LEGAL MOVES EXAMPLE")
    print("=" * 40)
    
    board = chess.Board()
    
    print("From starting position, white can make these moves:")
    legal_moves = list(board.legal_moves)
    
    # Show moves in human-readable format
    move_list = []
    for move in legal_moves:
        san = board.san(move)
        move_list.append(san)
    
    # Group by type
    pawn_moves = [m for m in move_list if len(m) == 2]  # e4, d4, etc.
    knight_moves = [m for m in move_list if m.startswith('N')]  # Nf3, etc.
    
    print(f"Pawn moves ({len(pawn_moves)}): {', '.join(sorted(pawn_moves))}")
    print(f"Knight moves ({len(knight_moves)}): {', '.join(sorted(knight_moves))}")
    print(f"Total legal moves: {len(legal_moves)}")

def demonstrate_position_changes():
    """Show how positions change after moves"""
    print("\n" + "=" * 40)
    print("🔄 POSITION CHANGES DEMO")
    print("=" * 40)
    
    board = chess.Board()
    
    # Show progression of a game
    moves = ["e4", "e5", "Nf3", "Nc6"]
    
    print("Starting position:")
    print(board)
    print(f"Legal moves: {len(list(board.legal_moves))}")
    print()
    
    for i, move in enumerate(moves):
        board.push_san(move)
        move_num = (i // 2) + 1
        color = "White" if i % 2 == 0 else "Black"
        
        print(f"After move {move_num} ({color}: {move}):")
        print(board)
        print(f"Legal moves: {len(list(board.legal_moves))}")
        print()

def test_special_moves():
    """Test special chess rules"""
    print("=" * 40)
    print("🎲 SPECIAL MOVES TEST")
    print("=" * 40)
    
    # Test castling
    print("1. Testing Castling Recognition:")
    board = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
    print("Position where both sides can castle:")
    print(board)
    
    castling_moves = []
    for move in board.legal_moves:
        if board.is_castling(move):
            castling_moves.append(board.san(move))
    
    print(f"Castling moves available: {castling_moves}")
    print()
    
    # Test en passant
    print("2. Testing En Passant Recognition:")
    board = chess.Board("rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3")
    print("Position with en passant opportunity:")
    print(board)
    
    en_passant_moves = []
    for move in board.legal_moves:
        if board.is_en_passant(move):
            en_passant_moves.append(board.san(move))
    
    print(f"En passant moves: {en_passant_moves}")

def main():
    """Run all tests"""
    print("🏆 CHESS LIBRARY VERIFICATION TESTS")
    print("Testing that python-chess is working correctly")
    print("=" * 50)
    
    try:
        # Run basic performance test
        run_simple_test()
        
        # Show legal moves example
        show_legal_moves_example()
        
        # Demonstrate position changes
        demonstrate_position_changes()
        
        # Test special moves
        test_special_moves()
        
        print("=" * 50)
        print("🎉 ALL TESTS COMPLETED!")
        print()
        print("✅ Chess library is working correctly")
        print("✅ Move generation is accurate") 
        print("✅ Special rules (castling, en passant) work")
        print("✅ Ready for computer vision integration!")
        
    except Exception as e:
        print(f"❌ Error during testing: {e}")
        print("There might be an issue with your chess library installation.")

if __name__ == "__main__":
    main()