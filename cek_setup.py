import time
import cv2
import mediapipe as mp

mp_hands = mp.solutions.hands
draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    raise SystemExit("Kamera tidak bisa dibuka. Tutup aplikasi lain yang memakai kamera.")

prev = time.perf_counter()
with mp_hands.Hands(model_complexity=0, max_num_hands=2) as hands:
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        result = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        for hand in result.multi_hand_landmarks or []:
            draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

        now = time.perf_counter()
        fps = 1 / max(now - prev, 1e-6)
        prev = now
        cv2.putText(frame, f"FPS {fps:.0f} | Q = keluar", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow("Cek Setup", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()
