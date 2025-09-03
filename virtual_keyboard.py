import cv2
import mediapipe as mp
import time
import pyautogui

# Hand tracking setup
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)

# Webcam
cap = cv2.VideoCapture(0)

# Keyboard layout
keys = [
    ["1","2","3","4","5","6","7","8","9","0"],
    ["Q","W","E","R","T","Y","U","I","O","P"],
    ["A","S","D","F","G","H","J","K","L",";"],
    ["Z","X","C","V","B","N","M",",",".","/"],
    ["SPACE","ENTER","DEL"]
]

# For storing typed text
typed_text = ""

# Finger to use → index fingertip
INDEX_TIP = 8

# Timing for dwell typing
hover_start_time = None
current_key = None
dwell_time_required = 1.0  # seconds

cv2.namedWindow("Virtual Keyboard", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Virtual Keyboard", 1280, 720)

# Draw keyboard
def draw_keyboard(img):
    button_positions = []

    h, w, _ = img.shape
    key_w = int(w / 14)   # smaller keys fit screen
    key_h = int(h / 10)

    x_start = int((w - (len(keys[0]) * (key_w + 5))) / 2)
    y_start = 180

    for row_index, row in enumerate(keys):
        for col_index, key in enumerate(row):
            x = x_start + col_index * (key_w + 5)
            y = y_start + row_index * (key_h + 5)
            cv2.rectangle(img, (x, y), (x + key_w, y + key_h), (255, 0, 255), -1)
            cv2.putText(img, key, (x + 10, y + int(key_h/1.5)),
                        cv2.FONT_HERSHEY_PLAIN, 2, (255,255,255), 2)
            button_positions.append((key, (x, y, key_w, key_h)))
    return img, button_positions

while True:
    ret, img = cap.read()
    if not ret:
        break
    img = cv2.flip(img, 1)

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    img, button_positions = draw_keyboard(img)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            h, w, _ = img.shape
            x_tip = int(hand_landmarks.landmark[INDEX_TIP].x * w)
            y_tip = int(hand_landmarks.landmark[INDEX_TIP].y * h)

            cv2.circle(img, (x_tip, y_tip), 10, (0, 255, 255), cv2.FILLED)

            key_detected = None
            for key, (x, y, key_w, key_h) in button_positions:
                if x < x_tip < x + key_w and y < y_tip < y + key_h:
                    cv2.rectangle(img, (x, y), (x + key_w, y + key_h), (0, 255, 0), -1)
                    cv2.putText(img, key, (x + 10, y + int(key_h/1.5)),
                                cv2.FONT_HERSHEY_PLAIN, 2, (255,255,255), 2)
                    key_detected = key
                    break

            # Handle dwell typing
            if key_detected:
                if current_key == key_detected:
                    if time.time() - hover_start_time >= dwell_time_required:
                        # Key press confirmed
                        if key_detected == "SPACE":
                            typed_text += " "
                            pyautogui.press("space")
                        elif key_detected == "ENTER":
                            typed_text += "\n"
                            pyautogui.press("enter")
                        elif key_detected == "DEL":
                            if len(typed_text) > 0:
                                typed_text = typed_text[:-1]
                                pyautogui.press("backspace")
                        else:
                            typed_text += key_detected
                            pyautogui.write(key_detected.lower())

                        hover_start_time = time.time()  # reset timer
                else:
                    current_key = key_detected
                    hover_start_time = time.time()
            else:
                current_key = None
                hover_start_time = None

    # Show typed text
    cv2.rectangle(img, (50, 50), (1200, 150), (0, 0, 0), -1)
    y_offset = 120
    for line in typed_text.split("\n"):
        cv2.putText(img, line, (60, y_offset), cv2.FONT_HERSHEY_PLAIN, 4, (0,255,0), 4)
        y_offset += 50

    cv2.imshow("Virtual Keyboard", img)

    if cv2.waitKey(1) == 27:  # ESC to quit
        break

cap.release()
cv2.destroyAllWindows()
cv2.waitKey(1)
