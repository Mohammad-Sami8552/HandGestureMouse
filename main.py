import cv2 as cv
import mediapipe as mp
import pyautogui as pa
import math

# Initialize video capture and mediapipe
cap = cv.VideoCapture(0)
hand_detector = mp.solutions.hands.Hands(max_num_hands=1)
drawing_utils = mp.solutions.drawing_utils
screen_width, screen_height = pa.size()
click_flag = False  # To prevent multiple clicks

while True:
    _, frame = cap.read()
    frame = cv.flip(frame, 1)
    frame_height, frame_width, _ = frame.shape
    rgb_frame = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
    output = hand_detector.process(rgb_frame)
    hands = output.multi_hand_landmarks

    if hands:
        for hand in hands:
            drawing_utils.draw_landmarks(frame, hand)
            landmarks = hand.landmark

            # Get coordinates of index finger tip and thumb tip
            index_finger = landmarks[8]
            thumb_finger = landmarks[4]

            # Convert to screen coordinates
            index_x = int(index_finger.x * frame_width)
            index_y = int(index_finger.y * frame_height)
            screen_x = int(index_finger.x * screen_width)
            screen_y = int(index_finger.y * screen_height)

            # Move mouse pointer
            pa.moveTo(screen_x, screen_y)

            # Draw circle at index tip
            cv.circle(frame, (index_x, index_y), 10, (0, 255, 255), -1)

            # Thumb coordinates
            thumb_x = int(thumb_finger.x * frame_width)
            thumb_y = int(thumb_finger.y * frame_height)
            cv.circle(frame, (thumb_x, thumb_y), 10, (255, 0, 255), -1)

            # Calculate Euclidean distance between index tip and thumb tip
            distance = math.hypot(index_x - thumb_x, index_y - thumb_y)

            # Click if fingers are close and click_flag is False
            if distance < 40 and not click_flag:
                click_flag = True
                pa.click()
                print("Click performed")

            # Reset flag when fingers move apart
            elif distance >= 40:
                click_flag = False

    cv.imshow("Virtual Mouse", frame)
    if cv.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv.destroyAllWindows()
