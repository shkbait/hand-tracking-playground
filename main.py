import cv2
import mediapipe as mp
import time

import numpy as np

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from gestures import calculate_angle
from gestures import recognize_gesture, get_finger_states, distance

from particles import Particle

particles = []


MODEL_PATH = "models/hand_landmarker.task"

CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]

options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(
        model_asset_path=MODEL_PATH
    ),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

detector = vision.HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Не удалось открыть камеру")

start_time = time.monotonic()

smooth_x = 0
smooth_y = 0

alpha = 0.25

trail = None
previous_position = None


try:
    while True:
        success, frame = cap.read()

        if not success:
            break

        frame = cv2.flip(frame, 1)

        height, width, _ = frame.shape

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        timestamp = int(
            (time.monotonic() - start_time) * 1000
        )

        result = detector.detect_for_video(
            mp_image,
            timestamp
        )

        hands = result.hand_landmarks

        for hand in hands:

            points = []

            gesture = recognize_gesture(hand)

            index_tip = hand[8]

            thumb_tip = hand[4]
            
            index_tip = hand[8]

            pinch_distance = distance(thumb_tip, index_tip)

            # target_x = index_tip.x * width
            # target_y = index_tip.y * height

            # smooth_x += (target_x - smooth_x) * alpha
            # smooth_y += (target_y - smooth_y) * alpha

            # x = int(smooth_x)
            # y = int(smooth_y)

            # radius = int(20 + pinch_distance * 300)

            # radius = max(15, min(radius, 100))

            # if trail is None:
            #     trail = np.zeros_like(frame)

            # trail = cv2.addWeighted(
            #     trail, 0.90,
            #     np.zeros_like(trail), 0,
            #     0
            # )

            # if previous_position is not None:
            #     cv2.line(
            #         trail,
            #         previous_position,
            #         (x, y),
            #         (255, 0, 255),
            #         8
            #     )

            # previous_position = (x, y)

            # for _ in range(10):
            #     particles.append(Particle(x, y))

            # glow = cv2.GaussianBlur(trail, (0, 0), 12)

            # frame = cv2.addWeighted(frame, 1.0, glow, 0.8, 0)
            
            # cv2.circle(
            #     frame,
            #     (x, y),
            #     radius + 8,
            #     (255, 0, 255),
            #     -1
            # )
            # cv2.circle(
            #     frame,
            #     (x, y),
            #     radius,
            #     (255, 255, 255),
            #     -1
            # )

            angle = calculate_angle(
                hand[5],
                hand[6],
                hand[7]
            )

            states = get_finger_states(hand)

            for finger, state in states.items():
                print(finger, state["angle"], state["straight"])

            cv2.putText(
                frame,
                gesture,
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.2,
                (0, 255, 0),
                2
            )

            for landmark in hand:
                x = int(landmark.x * width)
                y = int(landmark.y * height)
                points.append((x, y))

                cv2.circle(
                    frame,
                    (x, y),
                    5,
                    (0, 255, 0),
                    -1
                )

            for start, end in CONNECTIONS:
                cv2.line(
                    frame,
                    points[start],
                    points[end],
                    (255, 255, 0),
                    2
                )

        if len(hands) == 2:
            sorted_hands = sorted(
                hands,
                key=lambda hand: hand[0].x
            )

            left_hand = sorted_hands[0]
            right_hand = sorted_hands[1]

            left_top = left_hand[8]
            right_top = right_hand[8]

            left_bottom = left_hand[20]
            right_bottom = right_hand[20]

            points = [
                (int(left_top.x * width), int(left_top.y * height)),
                (int(right_top.x * width), int(right_top.y * height)),
                (int(right_bottom.x * width), int(right_bottom.y * height)),
                (int(left_bottom.x * width), int(left_bottom.y * height))
            ]

            polygon = np.array(points, dtype=np.int32)

            mask = np.zeros((height, width), dtype=np.uint8)

            cv2.fillPoly(mask, [polygon], (255, 255, 255))

            filtered = cv2.applyColorMap(
                frame,
                cv2.COLORMAP_JET
            )

            frame[mask == 255] = filtered[mask == 255]

            cv2.polylines(
                frame,
                [polygon],
                True,
                (255, 0, 255),
                3
            )


            # for particle in particles:
            #     particle.update()
            #     particle.draw(frame)

            # particles = [
            #     particle for particle in particles
            #     if particle.life > 0
            # ]

        cv2.imshow("Hand Tracking Playground", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    cap.release()
    detector.close()
    cv2.destroyAllWindows()
