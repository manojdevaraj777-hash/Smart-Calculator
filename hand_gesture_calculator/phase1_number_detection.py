import cv2
import mediapipe as mp
import time
import math
import numpy as np
import json
import os
import ctypes
from ctypes import wintypes

class Phase1NumberDetection:
    def __init__(self):
        # Initialize MediaPipe Hands
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            model_complexity=1,
            min_detection_confidence=0.75,
            min_tracking_confidence=0.8
        )
        self.mp_drawing = mp.solutions.drawing_utils
        
        # Initialize camera
        self.cap = cv2.VideoCapture(0)

        # Set camera resolution
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

        # Check if camera opened successfully
        if not self.cap.isOpened():
            print("Error: Could not open camera")
            exit()

        # Prefer to disable some automatic camera adjustments when possible
        # (many webcams/backends ignore these, but it's safe to attempt)
        try:
            self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
        except Exception:
            pass
        try:
            self.cap.set(cv2.CAP_PROP_AUTO_WB, 0)
        except Exception:
            pass

        # Create CLAHE for per-frame brightness/contrast stabilization
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        
        # Enable image stabilization processing by default
        self.stabilize_image = True
        
        # State variables
        self.detected_numbers = []  # Stores the sequence
        self.current_number = None
        self.detection_start_time = None
        self.hold_time = 1.0

        # Persist calculation history across app restarts
        self.history_file = os.path.join(os.path.dirname(__file__), 'calculator_history.json')
        self.calculation_history = self.load_history()
        
        # For stability
        self.finger_history = []
        self.history_size = 7
        # Operator history for temporal smoothing of gesture operators
        self.operator_history = []
        self.operator_history_size = 7
        # Combined detect value smoothing (numbers/operators)
        self.detect_value_history = []
        self.detect_value_history_size = 9

        # For landmark smoothing across frames
        self.prev_hands = []  # list of dicts: {'wrist':(x,y), 'landmarks':[...], 'last_seen':ts}
        self.landmark_smooth_alpha = 0.6  # previous-frame weight
        
        # For animation
        self.show_saved_animation = False
        self.animation_time = 0
        self.last_saved_number = None
        
        # Track last save time
        self.last_save_time = 0
        self.save_cooldown = 0.5
        self.awaiting_gesture_change = False
        self.last_saved_token = None
        
        # Track if hands were ever detected
        self.hands_detected_before = False

        # Delete button interaction states
        self.delete_tap_state = 0
        self.delete_first_tap_time = 0
        self.delete_just_triggered = False
        self.delete_active = False
        self.pause_detection = False

        # Live status message shown in UI
        self.status_message = "Ready"
        self.status_color = (0, 255, 0)
        self.status_until = 0

    def load_history(self):
        """Load previous calculation history from disk."""
        if not os.path.exists(self.history_file):
            return []
        try:
            with open(self.history_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            if isinstance(data, list):
                return data[-200:]
        except Exception:
            pass
        return []

    def save_history(self):
        """Save calculation history to disk."""
        try:
            with open(self.history_file, 'w', encoding='utf-8') as f:
                json.dump(self.calculation_history[-200:], f, indent=2)
        except Exception:
            pass

    def set_status(self, message, color=(0, 255, 0), duration=1.6):
        """Set short-lived UI status text for user feedback."""
        self.status_message = message
        self.status_color = color
        self.status_until = time.time() + duration

    def adaptive_px(self, palm_size, ratio, min_px, max_px):
        """Scale pixel thresholds by hand size to improve robustness at distance."""
        if palm_size is None:
            return min_px
        value = int(palm_size * ratio)
        return max(min_px, min(max_px, value))

    def append_history_entry(self, tokens, result):
        """Store a finalized expression and result in history."""
        if not tokens or result in (None, 'Err'):
            return

        expression = " ".join(map(str, tokens))

        entry = {
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'expression': expression,
            'result': self.format_result(result)
        }
        self.calculation_history.append(entry)
        self.calculation_history = self.calculation_history[-200:]
        self.save_history()

    def clear_history(self):
        """Clear persisted and in-memory calculation history."""
        self.calculation_history = []
        self.save_history()

    def is_number_token(self, token):
        try:
            float(str(token))
            return True
        except Exception:
            return False

    def is_binary_operator(self, token):
        return str(token) in ['+', '-', '*', '/', '%', '^']

    def can_append_token(self, token):
        """Validate expression grammar before appending a token."""
        token = str(token)
        if not self.detected_numbers:
            return self.is_number_token(token) or token == '√'

        prev = str(self.detected_numbers[-1])
        prev_is_num = self.is_number_token(prev)
        new_is_num = self.is_number_token(token)

        if new_is_num:
            return prev in ['√'] or self.is_binary_operator(prev)

        if token == '√':
            return self.is_binary_operator(prev)

        if self.is_binary_operator(token):
            return prev_is_num

        if token == '=':
            return prev_is_num

        return False

    def append_token(self, token):
        """Append token only when it keeps the expression valid."""
        token = str(token)
        if not self.can_append_token(token):
            return False, "Invalid sequence"
        self.detected_numbers.append(token)
        return True, "Saved"
        
    def count_fingers(self, hand_landmarks, handedness, frame_width, frame_height):
        """Count fingers accurately for a single hand."""
        finger_count = 0

        landmarks = []
        for landmark in hand_landmarks.landmark:
            x, y = int(landmark.x * frame_width), int(landmark.y * frame_height)
            landmarks.append((x, y))

        thumb_tip = landmarks[4]
        index_tip = landmarks[8]
        distance = math.sqrt((thumb_tip[0] - index_tip[0])**2 + (thumb_tip[1] - index_tip[1])**2)
        palm_size = math.hypot(landmarks[0][0] - landmarks[9][0], landmarks[0][1] - landmarks[9][1])
        ok_threshold = self.adaptive_px(palm_size, ratio=0.55, min_px=28, max_px=70)

        if distance < ok_threshold:
            return 0, landmarks, True, palm_size

        thumb_ip = landmarks[3]
        if handedness == 'Right':
            if thumb_tip[0] < thumb_ip[0]:
                finger_count += 1
        else:
            if thumb_tip[0] > thumb_ip[0]:
                finger_count += 1

        if landmarks[8][1] < landmarks[6][1]:
            finger_count += 1
        if landmarks[12][1] < landmarks[10][1]:
            finger_count += 1
        if landmarks[16][1] < landmarks[14][1]:
            finger_count += 1
        if landmarks[20][1] < landmarks[18][1]:
            finger_count += 1

        return finger_count, landmarks, False, palm_size

    def detect_operator(self, hand_info_list):
        """Detect operator based on original gesture rules."""
        if len(hand_info_list) == 0:
            return None

        # BOTH OK SIGNS = '='
        if len(hand_info_list) == 2:
            if hand_info_list[0].get('ok_sign', False) and hand_info_list[1].get('ok_sign', False):
                return '='

        # ONE FIST = '+'
        if len(hand_info_list) == 1:
            hand = hand_info_list[0]
            if hand['fingers'] == 0 and not hand.get('ok_sign', False):
                return '+'

        # TWO FISTS = '*'
        if len(hand_info_list) == 2:
            if (hand_info_list[0]['fingers'] == 0 and not hand_info_list[0].get('ok_sign', False) and
                hand_info_list[1]['fingers'] == 0 and not hand_info_list[1].get('ok_sign', False)):
                return '*'

        # BOTH THUMBS UP = '%'
        if len(hand_info_list) == 2:
            both_thumbs = []
            for hand_info in hand_info_list:
                lm = hand_info['landmarks']
                wrist = lm[0]
                thumb_tip = lm[4]
                thumb_ip = lm[3]
                index_tip, middle_tip, ring_tip, pinky_tip = lm[8], lm[12], lm[16], lm[20]
                index_kn, middle_kn, ring_kn, pinky_kn = lm[5], lm[9], lm[13], lm[17]

                thumb_up = (thumb_ip[1] - thumb_tip[1]) > 30 and (thumb_tip[1] < wrist[1] + 40)
                idx_folded = (index_tip[1] - index_kn[1]) > 25
                mid_folded = (middle_tip[1] - middle_kn[1]) > 25
                ring_folded = (ring_tip[1] - ring_kn[1]) > 25
                pinky_folded = (pinky_tip[1] - pinky_kn[1]) > 25
                folded_count = sum((idx_folded, mid_folded, ring_folded, pinky_folded))

                both_thumbs.append(thumb_up and folded_count >= 3)

            if all(both_thumbs):
                return '%'

        # BOTH INDEX HORIZONTAL = '='
        if len(hand_info_list) == 2:
            horizontal_indexes = []
            for hand_info in hand_info_list:
                if hand_info['fingers'] != 1:
                    horizontal_indexes.append(False)
                    continue
                landmarks = hand_info['landmarks']
                wrist = landmarks[0]
                index_tip = landmarks[8]
                horizontal_indexes.append(abs(index_tip[1] - wrist[1]) < 100)
            if all(horizontal_indexes):
                return '='

        # ONE INDEX HORIZONTAL = '-'
        for hand_info in hand_info_list:
            if hand_info['fingers'] == 1:
                landmarks = hand_info['landmarks']
                wrist = landmarks[0]
                index_tip = landmarks[8]
                if abs(index_tip[1] - wrist[1]) < 100:
                    return '-'

        # ONE THUMB UP = '/'
        for hand_info in hand_info_list:
            lm = hand_info['landmarks']
            wrist = lm[0]
            thumb_tip = lm[4]
            thumb_ip = lm[3]
            index_tip, middle_tip, ring_tip, pinky_tip = lm[8], lm[12], lm[16], lm[20]
            index_kn, middle_kn, ring_kn, pinky_kn = lm[5], lm[9], lm[13], lm[17]

            thumb_up = (thumb_ip[1] - thumb_tip[1]) > 30 and (thumb_tip[1] < wrist[1] + 40)
            idx_folded = (index_tip[1] - index_kn[1]) > 25
            mid_folded = (middle_tip[1] - middle_kn[1]) > 25
            ring_folded = (ring_tip[1] - ring_kn[1]) > 25
            pinky_folded = (pinky_tip[1] - pinky_kn[1]) > 25
            folded_count = sum((idx_folded, mid_folded, ring_folded, pinky_folded))

            if thumb_up and folded_count >= 3:
                return '/'

        # TWO FINGERS DOWN = '^'
        for hand_info in hand_info_list:
            if hand_info['fingers'] == 2:
                landmarks = hand_info['landmarks']
                wrist = landmarks[0]
                index_tip = landmarks[8]
                middle_tip = landmarks[12]
                if index_tip[1] > wrist[1] + 80 and middle_tip[1] > wrist[1] + 80:
                    return '^'

        # THREE FINGERS DOWN = 'sqrt'
        for hand_info in hand_info_list:
            landmarks = hand_info['landmarks']
            wrist = landmarks[0]
            tips = [landmarks[i] for i in (8, 12, 16, 20)]
            knuckles = [landmarks[i] for i in (5, 9, 13, 17)]

            down_flags = []
            for tip, knuckle in zip(tips, knuckles):
                down_flags.append((tip[1] - knuckle[1]) > 35)

            down_count = sum(down_flags)
            if down_count == 3 and all(tip[1] > wrist[1] for tip, flag in zip(tips, down_flags) if flag):
                return 'sqrt'

        return None
    
    def get_stable_finger_count(self, new_count):
        """Get stable finger count using history"""
        self.finger_history.append(new_count)
        if len(self.finger_history) > self.history_size:
            self.finger_history.pop(0)
        
        if self.finger_history:
            return max(set(self.finger_history), key=self.finger_history.count)
        return new_count

    def get_stable_operator(self, new_op):
        """Return temporally stable operator using recent history."""
        self.operator_history.append(new_op)
        if len(self.operator_history) > self.operator_history_size:
            self.operator_history.pop(0)

        non_none = [o for o in self.operator_history if o is not None]
        if not non_none:
            return None
        most = max(set(non_none), key=non_none.count)
        # Use majority on non-None history so operators are not suppressed by empty frames.
        if non_none.count(most) >= (len(non_none) // 2) + 1:
            return most
        return None

    def get_stable_detect_value(self, new_value):
        """Stabilize final detected token (number or operator) across frames."""
        self.detect_value_history.append(new_value)
        if len(self.detect_value_history) > self.detect_value_history_size:
            self.detect_value_history.pop(0)

        if not self.detect_value_history:
            return new_value
        return max(set(self.detect_value_history), key=self.detect_value_history.count)

    def smooth_hands(self, hand_info_list):
        """Smooth landmarks across frames by matching wrists to previous hands.

        Returns a new list of hand_info dicts with smoothed 'landmarks'.
        """
        now = time.time()
        out_list = []

        # helper to compute wrist dist
        def dist(a, b):
            return math.hypot(a[0]-b[0], a[1]-b[1])

        used_prev = set()

        for cur in hand_info_list:
            cur_wrist = cur['landmarks'][0]
            match_idx = None
            best_d = 1e9
            for i, p in enumerate(self.prev_hands):
                d = dist(cur_wrist, p['wrist'])
                if d < best_d:
                    best_d = d
                    match_idx = i

            # if close enough, smooth against previous
            if match_idx is not None and best_d < 120:
                prev = self.prev_hands[match_idx]
                smoothed = []
                alpha = self.landmark_smooth_alpha
                for (px, py), (cx, cy) in zip(prev['landmarks'], cur['landmarks']):
                    sx = int(px * alpha + cx * (1.0 - alpha))
                    sy = int(py * alpha + cy * (1.0 - alpha))
                    smoothed.append((sx, sy))

                # update prev hand
                prev['landmarks'] = smoothed
                prev['wrist'] = smoothed[0]
                prev['last_seen'] = now
                out = cur.copy()
                out['landmarks'] = smoothed
                out_list.append(out)
                used_prev.add(match_idx)
            else:
                # new hand, add to prev_hands
                new_entry = {
                    'wrist': cur_wrist,
                    'landmarks': cur['landmarks'][:],
                    'last_seen': now
                }
                self.prev_hands.append(new_entry)
                out_list.append(cur)

        # prune old prev_hands
        self.prev_hands = [p for p in self.prev_hands if now - p['last_seen'] < 1.0]

        return out_list

    def normalize_frame(self, frame):
        """Apply CLAHE on luminance and light unsharp mask to stabilize brightness/contrast."""
        if not self.stabilize_image or self.clahe is None:
            return frame
        try:
            # Convert to YCrCb (luminance = Y)
            ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
            y, cr, cb = cv2.split(ycrcb)
            # Apply CLAHE to Y channel
            y = self.clahe.apply(y)
            # Merge back and convert
            ycrcb = cv2.merge((y, cr, cb))
            out = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)

            # Slight unsharp mask to improve perceived sharpness
            blur = cv2.GaussianBlur(out, (0, 0), sigmaX=1.0)
            out = cv2.addWeighted(out, 1.15, blur, -0.15, 0)
            return out
        except Exception:
            return frame
    
    def enhance_frame(self, frame):
        # Convert to LAB color space for brightness/contrast adjustments
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l = self.clahe.apply(l)
        enhanced_lab = cv2.merge((l, a, b))
        enhanced_frame = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)

        # Apply Gaussian blur for noise reduction
        enhanced_frame = cv2.GaussianBlur(enhanced_frame, (5, 5), 0)
        return enhanced_frame

    def process_frame(self, frame):
        # Enhance the frame for better clarity
        frame = self.enhance_frame(frame)
        return frame

    def run(self):
        print("=" * 60)
        print("SMART GESTURE CALCULATOR")
        print("=" * 60)
        print("\n📋 GESTURE GUIDE:")
        print("   👌👌 Both OK signs = =")
        print("   👊 One fist = +")
        print("   ☝️➡️ One index horizontal = -")
        print("   ☝️☝️➡️ Both index horizontal = =")
        print("   👊👊 Two fists = *")
        print("   👍 One thumb up = /")
        print("   👍👍 Both thumbs up = %")
        print("   ✌️⬇️ Two fingers down = ^")
        print("   3 fingers down = √ (sqrt)")
        print("   1-5 fingers = numbers 1-5")
        print("   Two hands = numbers 6-10")
        print(f"\n⏱️ Hold for {self.hold_time} second to store")
        print("\n🎮 CONTROLS:")
        print("   f - Toggle fullscreen")
        print("   r - Reset sequence")
        print("   c - Clear history")
        print("   q - Quit")
        print("-" * 60)
        
        # Create window
        cv2.namedWindow('Smart Gesture Calculator', cv2.WINDOW_NORMAL)
        cv2.setWindowProperty('Smart Gesture Calculator', cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        # Robustly bring the OpenCV window to the foreground on Windows.
        # This function will try ShowWindow, SetForegroundWindow and
        # briefly toggle TOPMOST to force the window above others.
        def bring_window_to_front(win_name: str) -> bool:
            try:
                user32 = ctypes.WinDLL('user32', use_last_error=True)
                FindWindow = user32.FindWindowW
                SetForegroundWindow = user32.SetForegroundWindow
                ShowWindow = user32.ShowWindow
                SetWindowPos = user32.SetWindowPos

                SW_SHOW = 5
                HWND_TOPMOST = -1
                HWND_NOTOPMOST = -2
                SWP_NOMOVE = 0x0002
                SWP_NOSIZE = 0x0001

                FindWindow.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR]
                hwnd = FindWindow(None, win_name)
                if not hwnd:
                    return False

                # Ensure visible
                ShowWindow(hwnd, SW_SHOW)

                # Make topmost then remove topmost to force z-order
                try:
                    SetWindowPos(hwnd, HWND_TOPMOST, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE)
                    SetForegroundWindow(hwnd)
                    SetWindowPos(hwnd, HWND_NOTOPMOST, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE)
                except Exception:
                    # Fallback to just SetForegroundWindow
                    SetForegroundWindow(hwnd)

                return True
            except Exception:
                return False
        # helper to draw a sqrt glyph (OpenCV fonts don't reliably render the Unicode √)
        def draw_sqrt_symbol(img, x, y, scale=1.0, color=(0, 255, 0), thickness=2):
            # x,y approximate baseline start. Construct a check-like root symbol.
            h = int(12 * scale)
            p1 = (int(x), int(y + h//4))
            p2 = (int(x + 8*scale), int(y + h))
            p3 = (int(x + 18*scale), int(y - int(10*scale)))
            p4 = (int(x + 40*scale), int(y - int(10*scale)))
            pts = np.array([p1, p2, p3, p4], dtype=np.int32)
            cv2.polylines(img, [pts], False, color, max(1, int(thickness)))
        def draw_check(img, x0, y0, scale=1.0, color=(0, 255, 0), thickness=4):
            p1 = (int(x0), int(y0))
            p2 = (int(x0 + 10*scale), int(y0 + 14*scale))
            p3 = (int(x0 + 30*scale), int(y0 - 10*scale))
            cv2.polylines(img, [np.array([p1, p2, p3], dtype=np.int32)], False, color, thickness)
        
        # We'll attempt to bring the window to front for the first few frames
        front_brought = False
        front_attempts = 0
        max_front_attempts = 12

        while True:
            ret, frame = self.cap.read()
            if not ret:
                print("Failed to grab frame")
                break
            
            # Flip frame horizontally
            frame = cv2.flip(frame, 1)

            # Stabilize brightness/contrast/sharpness per-frame (CLAHE + unsharp)
            if self.stabilize_image:
                frame = self.normalize_frame(frame)
            h, w, _ = frame.shape
            
            # Process hands
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.hands.process(rgb_frame)
            
            # Create overlay for text panels
            overlay = frame.copy()
            
            # Top panel
            cv2.rectangle(overlay, (0, 0), (w, 100), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
            
            cv2.putText(frame, "SMART GESTURE CALCULATOR", (w//2 - 250, 50), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 0), 3)
            
            # Right panel for stored values
            panel_width = 300
            cv2.rectangle(overlay, (w - panel_width, 100), (w, h), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
            
            cv2.putText(frame, "STORED VALUES", (w - panel_width + 40, 150),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 0), 2)
            cv2.line(frame, (w - panel_width + 20, 165), (w - 20, 165), (100, 100, 100), 2)
            
            # Display stored values
            if self.detected_numbers:
                y_offset = 200
                # build tokens and lines (tokens are space-separated)
                tokens = list(map(str, self.detected_numbers[-15:]))

                # simple greedy line builder by character length
                lines_tokens = []
                cur = []
                cur_len = 0
                for t in tokens:
                    add_len = len(t) + (1 if cur else 0)
                    if cur_len + add_len <= 20:
                        cur.append(t)
                        cur_len += add_len
                    else:
                        lines_tokens.append(cur)
                        cur = [t]
                        cur_len = len(t)
                if cur:
                    lines_tokens.append(cur)

                for i, line_tokens in enumerate(lines_tokens[:5]):
                    x = w - panel_width + 30
                    y = y_offset + (i * 35)
                    for t in line_tokens:
                        if t == '√':
                            draw_sqrt_symbol(frame, x, y - 8, scale=1.2, color=(0, 255, 0), thickness=2)
                            x += 45
                        else:
                            cv2.putText(frame, t, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                            ts = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]
                            x += ts[0] + 12
                
                # --- Delete button (replaces Total) ---
                btn_x1 = w - panel_width + 30
                btn_y2 = h - 50
                btn_y1 = btn_y2 - 35
                btn_x2 = w - 40
                self.delete_button_rect = (btn_x1, btn_y1, btn_x2, btn_y2)
                btn_color = (0, 0, 255) if getattr(self, 'delete_active', False) else (60, 60, 220)
                cv2.rectangle(frame, (btn_x1, btn_y1), (btn_x2, btn_y2), btn_color, -1)
                cv2.rectangle(frame, (btn_x1, btn_y1), (btn_x2, btn_y2), (255,255,255), 2)
                cv2.putText(frame, "Delete Last", (btn_x1 + 10, btn_y1 + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

                # --- Hand-based delete button interaction (double-tap logic) ---
                delete_hovered = False
                if results.multi_hand_landmarks:
                    for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
                        wrist = hand_landmarks.landmark[0]
                        x = int(wrist.x * w)
                        y = int(wrist.y * h)
                        if btn_x1 < x < btn_x2 and btn_y1 < y < btn_y2:
                            delete_hovered = True
                            break
                # Double-tap state variables
                if not hasattr(self, 'delete_tap_state'):
                    self.delete_tap_state = 0  # 0: idle, 1: first tap done
                    self.delete_first_tap_time = 0
                double_tap_window = 2.0  # seconds
                if delete_hovered:
                    if self.delete_tap_state == 0:
                        self.delete_tap_state = 1
                        self.delete_first_tap_time = time.time()
                        self.delete_active = True
                        self.pause_detection = True
                    elif self.delete_tap_state == 1:
                        if time.time() - self.delete_first_tap_time < double_tap_window:
                            if not getattr(self, 'delete_just_triggered', False):
                                if self.detected_numbers:
                                    self.detected_numbers.pop()
                                    # Reset detection latch after manual delete.
                                    self.current_number = None
                                    self.detection_start_time = None
                                    self.awaiting_gesture_change = False
                                    self.last_saved_token = None
                                    self.detect_value_history = []
                                    self.set_status("Deleted last token", (0, 255, 255), 1.4)
                                self.delete_just_triggered = True
                        self.delete_active = True
                        self.pause_detection = True
                else:
                    if self.delete_tap_state == 1:
                        # If hand leaves, allow for second tap within window
                        if time.time() - self.delete_first_tap_time > double_tap_window:
                            self.delete_tap_state = 0
                            self.delete_first_tap_time = 0
                            self.delete_just_triggered = False
                    else:
                        self.delete_tap_state = 0
                        self.delete_first_tap_time = 0
                        self.delete_just_triggered = False
                    self.delete_active = False
                    self.pause_detection = False
            else:
                cv2.putText(frame, "No values stored", (w - panel_width + 40, 300),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (150, 150, 150), 2)
                # Ensure delete interaction cannot keep detection paused when list is empty.
                self.delete_active = False
                self.pause_detection = False
                self.delete_tap_state = 0
                self.delete_first_tap_time = 0
                self.delete_just_triggered = False
            
            total_fingers = 0
            hand_details = []
            hand_info_list = []
            
            detected_operator = None
            
            if results.multi_hand_landmarks:
                # Set flag that hands have been detected
                self.hands_detected_before = True
                
                for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
                    handedness = results.multi_handedness[idx].classification[0].label
                    fingers, landmarks, is_ok, palm_size = self.count_fingers(hand_landmarks, handedness, w, h)
                    
                    hand_info_list.append({
                        'hand': handedness,
                        'fingers': fingers,
                        'landmarks': landmarks,
                        'ok_sign': is_ok,
                        'palm_size': palm_size
                    })
                    
                    total_fingers += fingers
                    hand_details.append(f"{handedness[0]}:{fingers}")
                    
                    # Draw hand label
                    x = int(hand_landmarks.landmark[0].x * w)
                    y = int(hand_landmarks.landmark[0].y * h) - 40
                    
                    # Show OK sign label
                    if is_ok:
                        cv2.rectangle(frame, (x-15, y-30), (x+100, y+5), (0, 0, 0), -1)
                        cv2.putText(frame, f"{handedness[0]}:OK", (x, y-10),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                    else:
                        cv2.rectangle(frame, (x-15, y-30), (x+100, y+5), (0, 0, 0), -1)
                        cv2.putText(frame, f"{handedness[0]}:{fingers}", (x, y-10),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                    
                    # Draw landmarks
                    self.mp_drawing.draw_landmarks(
                        frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS,
                        self.mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2),
                        self.mp_drawing.DrawingSpec(color=(255, 255, 255), thickness=2)
                    )
                
                # Smooth landmarks across frames to reduce jitter before detection
                hand_info_list = self.smooth_hands(hand_info_list)

                # Detect operator
                detected_operator_raw = self.detect_operator(hand_info_list)
                # temporal smoothing for operator
                detected_operator = self.get_stable_operator(detected_operator_raw)
                stable_total = self.get_stable_finger_count(total_fingers)
                
                # Show detection info
                hand_text = " + ".join(hand_details)
                cv2.putText(frame, f"Hands: {hand_text}", (30, 80),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                if detected_operator:
                    # draw "Detected:" label then glyph/text after it
                    label = "Detected: "
                    font = cv2.FONT_HERSHEY_SIMPLEX
                    cv2.putText(frame, label, (30, 120), font, 1, (255, 165, 0), 3)
                    lbl_w = cv2.getTextSize(label, font, 1, 3)[0][0]
                    if detected_operator == 'sqrt':
                        draw_sqrt_symbol(frame, 30 + lbl_w + 8, 120 - 8, scale=1.8, color=(255, 165, 0), thickness=3)
                    else:
                        cv2.putText(frame, detected_operator, (30 + lbl_w + 8, 120), font, 1, (255, 165, 0), 3)
                    detect_value = detected_operator
                else:
                    cv2.putText(frame, f"Detected: {stable_total}", (30, 120),
                               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)
                    detect_value = stable_total

                detect_value = self.get_stable_detect_value(detect_value)
                
                current_time = time.time()
                
                # Detection logic
                if self.current_number != detect_value:
                    self.current_number = detect_value
                    self.detection_start_time = current_time
                    # Require the user to change gesture before accepting next token.
                    if self.awaiting_gesture_change and detect_value != self.last_saved_token:
                        self.awaiting_gesture_change = False
                else:
                    time_held = current_time - self.detection_start_time
                    
                    # Progress bar
                    progress = min(time_held / self.hold_time, 1.0)
                    bar_width = 250
                    filled_width = int(bar_width * progress)
                    
                    cv2.rectangle(frame, (w - 500, 50), (w - 250, 80), (100, 100, 100), -1)
                    
                    if progress < 0.5:
                        color = (0, 0, 255)
                    elif progress < 0.8:
                        color = (0, 255, 255)
                    else:
                        color = (0, 255, 0)
                    
                    cv2.rectangle(frame, (w - 500, 50), (w - 500 + filled_width, 80), color, -1)
                    cv2.putText(frame, f"HOLD: {max(0, self.hold_time - time_held):.1f}s", 
                               (w - 490, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                    
                    # Save if held long enough
                    if time_held >= self.hold_time:
                        if current_time - self.last_save_time > self.save_cooldown:
                            if not getattr(self, 'pause_detection', False):  # Prevent storing while deleting
                                if self.awaiting_gesture_change:
                                    continue
                                # store symbol for sqrt for clearer sequence
                                save_value = '√' if detect_value == 'sqrt' else detect_value
                                if save_value == '=':
                                    ok, message = self.finalize_current_expression()
                                    self.last_saved_number = '=' if ok else 'Err'
                                    if ok:
                                        self.last_saved_token = '='
                                        self.awaiting_gesture_change = True
                                        self.set_status(f"Calculated: {message}", (0, 255, 0), 1.8)
                                    else:
                                        self.set_status(message, (0, 0, 255), 1.8)
                                    print(f"✓ Calculated: {message}" if ok else f"✗ {message}")
                                else:
                                    saved, message = self.append_token(save_value)
                                    if saved:
                                        self.last_saved_number = save_value
                                        self.last_saved_token = save_value
                                        self.awaiting_gesture_change = True
                                        self.set_status(f"Saved: {save_value}", (0, 255, 0), 1.4)
                                        print(f"✓ Saved: {save_value}")
                                    else:
                                        self.last_saved_number = 'Err'
                                        self.set_status(f"{message}: {save_value}", (0, 0, 255), 1.8)
                                        print(f"✗ {message}: {save_value}")
                                self.show_saved_animation = True
                                self.animation_time = current_time
                                self.last_save_time = current_time
                                self.detection_start_time = current_time
                
                # Show large current value
                # Draw a transparent black center circle with cyan text
                overlay = frame.copy()
                center_bg_color = (0, 0, 0)
                center_text_color = (0, 255, 0)  # Green, matching stored number box
                cv2.circle(overlay, (w//2, h//2), 80, center_bg_color, -1)
                alpha = 0.6  # 0=fully transparent, 1=solid
                cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
                if detect_value == 'sqrt':
                    # draw large sqrt glyph centered
                    scale = 3.0
                    glyph_x = w//2 - int(20 * scale)
                    glyph_y = h//2 + int(12 * scale)
                    draw_sqrt_symbol(frame, glyph_x, glyph_y, scale=scale, color=center_text_color, thickness=6)
                else:
                    display_value = str(detect_value)
                    text_size = cv2.getTextSize(display_value, cv2.FONT_HERSHEY_SIMPLEX, 3, 5)[0]
                    text_x = w//2 - text_size[0]//2
                    text_y = h//2 + text_size[1]//2
                    cv2.putText(frame, display_value, (text_x, text_y),
                               cv2.FONT_HERSHEY_SIMPLEX, 3, center_text_color, 5)
                
            else:
                # Only show "SHOW YOUR HANDS" if hands were never detected before
                if not self.hands_detected_before:
                    text = "SHOW YOUR HANDS"
                    font = cv2.FONT_HERSHEY_SIMPLEX
                    scale = 2
                    thickness = 4
                    ts = cv2.getTextSize(text, font, scale, thickness)[0]
                    text_x = w//2 - ts[0]//2
                    text_y = h//2 + ts[1]//2
                    cv2.putText(frame, text, (text_x, text_y), font, scale, (255, 255, 0), thickness)
                self.finger_history = []
                self.operator_history = []
                self.current_number = None
            
            # Saved animation: show a large tick + value/operator on the right side
            if self.show_saved_animation and self.last_saved_number is not None:
                pass  # No tick mark or value display

            # Show the result at the bottom instead of stored values
            result = None
            if self.detected_numbers:
                tokens = self.build_expression_tokens()
                result = self.evaluate_expression(tokens)
            if result is not None:
                result_text = f"Result : {self.format_result(result)}"
                font = cv2.FONT_HERSHEY_SIMPLEX
                scale = 1.5
                thickness = 3
                ts = cv2.getTextSize(result_text, font, scale, thickness)[0]
                text_x = w//2 - ts[0]//2
                text_y = h - 30
                # Draw green rectangle background
                rect_pad_x = 30
                rect_pad_y = 15
                rect_x1 = text_x - rect_pad_x
                rect_y1 = text_y - ts[1] - rect_pad_y//2
                rect_x2 = text_x + ts[0] + rect_pad_x
                rect_y2 = text_y + rect_pad_y//2
                cv2.rectangle(frame, (rect_x1, rect_y1), (rect_x2, rect_y2), (0, 255, 0), -1)
                # Draw the result text in black for contrast
                cv2.putText(frame, result_text, (text_x, text_y), font, scale, (0, 0, 0), thickness)

            # Show short status messages for user guidance
            if time.time() < self.status_until and self.status_message:
                cv2.rectangle(frame, (20, h - 110), (520, h - 70), (0, 0, 0), -1)
                cv2.putText(frame, self.status_message, (30, h - 82), cv2.FONT_HERSHEY_SIMPLEX, 0.8, self.status_color, 2)

            cv2.imshow('Smart Gesture Calculator', frame)

            # Try to bring window to front on Windows during first frames.
            # Doing this after the first imshow reduces race conditions.
            if not front_brought and front_attempts < max_front_attempts:
                try:
                    ok = bring_window_to_front('Smart Gesture Calculator')
                    front_attempts += 1
                    if ok:
                        front_brought = True
                except Exception:
                    front_attempts += 1
            
            # Handle keys
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('r'):
                self.detected_numbers = []
                self.finger_history = []
                self.operator_history = []
                self.detect_value_history = []
                self.last_save_time = 0
                self.awaiting_gesture_change = False
                self.last_saved_token = None
                self.hands_detected_before = False
                self.current_number = None
                self.detection_start_time = None
                self.set_status("Expression reset", (0, 255, 255), 1.5)
                print("\n🔄 Reset complete!")
            elif key == ord('c'):
                self.clear_history()
                self.set_status("History cleared", (0, 255, 255), 1.5)
                print("\n🧹 History cleared!")
            elif key == ord('f'):
                fullscreen = cv2.getWindowProperty('Smart Gesture Calculator', cv2.WND_PROP_FULLSCREEN)
                if fullscreen == cv2.WINDOW_FULLSCREEN:
                    cv2.setWindowProperty('Smart Gesture Calculator', cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)
                else:
                    cv2.setWindowProperty('Smart Gesture Calculator', cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        
        self.cap.release()
        cv2.destroyAllWindows()

    def build_expression_tokens(self):
        """Convert captured gesture sequence into calculator tokens."""
        tokens = []
        for t in self.detected_numbers:
            tokens.append(str(t))
        return tokens

    def finalize_current_expression(self):
        """Evaluate and store the current expression when '=' is triggered."""
        tokens = self.build_expression_tokens()
        if not tokens:
            return False, "Empty expression"

        result = self.evaluate_expression(tokens)
        if result == 'Err' or result is None:
            return False, "Invalid expression"

        self.append_history_entry(tokens, result)
        formatted_result = self.format_result(result)
        # Keep result as next starting value, similar to calculators.
        self.detected_numbers = [formatted_result]
        return True, formatted_result

    def format_result(self, result):
        """Format numeric results for clean on-screen display."""
        if isinstance(result, str):
            return result
        if isinstance(result, float):
            if abs(result - round(result)) < 1e-9:
                return str(int(round(result)))
            return f"{result:.6f}".rstrip('0').rstrip('.')
        return str(result)

    def evaluate_expression(self, tokens):
        """Safe expression evaluator for +, -, *, /, %, ^ and unary √."""
        if not tokens:
            return None

        ops = {'+': 1, '-': 1, '*': 2, '/': 2, '%': 2, '^': 3, '√': 4}
        right_assoc = {'^'}

        def is_number(tok):
            try:
                float(tok)
                return True
            except Exception:
                return False

        # Infix to RPN (Shunting-yard)
        output = []
        stack = []

        for tok in tokens:
            tok = str(tok)
            if is_number(tok):
                output.append(float(tok))
            elif tok == '√':
                stack.append(tok)
            elif tok in ops:
                while stack and stack[-1] in ops:
                    top = stack[-1]
                    if ((tok not in right_assoc and ops[top] >= ops[tok]) or
                        (tok in right_assoc and ops[top] > ops[tok])):
                        output.append(stack.pop())
                    else:
                        break
                stack.append(tok)
            else:
                return 'Err'

        while stack:
            output.append(stack.pop())

        # Evaluate RPN
        st = []
        try:
            for tok in output:
                if isinstance(tok, float):
                    st.append(tok)
                    continue

                if tok == '√':
                    if not st:
                        return 'Err'
                    a = st.pop()
                    if a < 0:
                        return 'Err'
                    st.append(math.sqrt(a))
                    continue

                if len(st) < 2:
                    return 'Err'
                b = st.pop()
                a = st.pop()

                if tok == '+':
                    st.append(a + b)
                elif tok == '-':
                    st.append(a - b)
                elif tok == '*':
                    st.append(a * b)
                elif tok == '/':
                    if b == 0:
                        return 'Err'
                    st.append(a / b)
                elif tok == '%':
                    if b == 0:
                        return 'Err'
                    st.append(a % b)
                elif tok == '^':
                    st.append(a ** b)
                else:
                    return 'Err'

            if len(st) != 1:
                return 'Err'
            return st[0]
        except Exception:
            return 'Err'