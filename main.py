import cv2
import mediapipe as mp
import threading
import time
import pygame   # ✅ ADD THIS

pygame.mixer.init()



# Sound files
keys = ["c", "d", "e", "f", "g"]
sound_files = {
    "c": "sounds/c.wav",
    "d": "sounds/d.wav",
    "e": "sounds/e.wav",
    "f": "sounds/f.wav",
    "g": "sounds/g.wav"
}

# Play sound (thread to avoid lag)
def play_sound(note):
    pygame.mixer.Sound(sound_files[note]).play()

# Mediapipe setup
mp_hands = mp.solutions.hands
hands = mp_hands.Hands()
mp_draw = mp.solutions.drawing_utils

# Webcam
cap = cv2.VideoCapture(0)

key_width = 120
last_played = {}

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    # Draw keys
    for i, key in enumerate(keys):
        x1 = i * key_width
        x2 = (i + 1) * key_width

        cv2.rectangle(frame, (x1, h-150), (x2, h), (255, 255, 255), -1)
        cv2.putText(frame, key.upper(), (x1+40, h-50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)

    # Hand detection
    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Index finger tip
            x = int(hand_landmarks.landmark[8].x * w)
            y = int(hand_landmarks.landmark[8].y * h)

            cv2.circle(frame, (x, y), 10, (0, 0, 255), -1)

            # Check key press
            if y > h - 150:
                key_index = x // key_width
                if 0 <= key_index < len(keys):
                    note = keys[key_index]

                    # Cooldown system
                    if note not in last_played or time.time() - last_played[note] > 0.4:
                        play_sound(note)
                        last_played[note] = time.time()

    cv2.imshow("Gesture Piano", frame)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC key
        break

cap.release()
cv2.destroyAllWindows()