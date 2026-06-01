# main.py

import os
import sys

def clear_screen():
    os.system('cls' if os.name == 'nt' else 'clear')

def main():
    clear_screen()
    print("=" * 60)
    print("             SMART HAND GESTURE CALCULATOR")
    print("=" * 60)
    print("\n📋 GESTURE GUIDE:")
    print("   👌+👌 Both OK = =")
    print("   👊 One fist = +")
    print("   ☝️ Horizontal = -")
    print("   ☝️+☝️ Horizontal = =")
    print("   👊+👊 Two fists = *")
    print("   👍 One thumb up = /")
    print("   👍+👍 Both thumbs up = %")
    print("   ✌️ Pointing down = ^")
    print("   3 fingers down = √")
    print("   1-5 fingers = numbers 1-5")
    print("   Two hands = numbers 6-10 (sum of fingers)")
    print(f"\n⏱️ Hold for 1 second to store")
    print("\nPress 'q' to quit when in the program")
    print("Press 'c' in app to clear saved history")
    input("\nPress Enter to start...")
    
    from phase1_number_detection import Phase1NumberDetection
    try:
        phase1 = Phase1NumberDetection()
        phase1.run()
    except RuntimeError as exc:
        print(f"\nCamera error: {exc}")
        print("\nTips:")
        print("1. Close Zoom/Teams/Meet/Camera app and run again")
        print("2. Reconnect USB camera if external")
        print("3. Check Windows Camera Privacy settings")
        print("4. Restart VS Code terminal and retry")
    
    print("\nCalculator closed.")
    sys.exit(0)

if __name__ == "__main__":
    main()