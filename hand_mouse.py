import cv2
import mediapipe as mp
import pyautogui
import math

# Ukuran layar
screen_w, screen_h = pyautogui.size()

# MediaPipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

mp_draw = mp.solutions.drawing_utils

def distance(p1, p2):
    return math.hypot(p2.x - p1.x, p2.y - p1.y)

# Kamera
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Kamera tidak dapat dibuka!")
    exit()

while True:
    success, frame = cap.read()

    if not success:
        break

    frame = cv2.flip(frame, 2)

    frame_h, frame_w, _ = frame.shape

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for hand in result.multi_hand_landmarks:

            # Gambar landmark
            mp_draw.draw_landmarks(
                frame,
                hand,
                mp_hands.HAND_CONNECTIONS
            )

            # Ujung jari telunjuk (ID 8)
            index_finger = hand.landmark[8]
            thumb = hand.landmark[4]
            
            jarak = distance(thumb, index_finger)
            
            if jarak < 0.05:
                pyautogui.click()
                
            x = int(index_finger.x * frame_w)
            y = int(index_finger.y * frame_h)

            # Titik indikator
            cv2.circle(frame, (x, y), 10, (0, 255, 0), -1)

            # Konversi koordinat kamera ke layar
            mouse_x = screen_w / frame_w * x
            mouse_y = screen_h / frame_h * y

            # Gerakkan mouse
            pyautogui.moveTo(mouse_x, mouse_y)

    cv2.imshow("Hand Mouse Control", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()