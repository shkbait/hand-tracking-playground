
import math

import math

FINGER_POINTS = {
    "index": (5, 6, 8),
    "middle": (9, 10, 12),
    "ring": (13, 14, 16),
    "pinky": (17, 18, 20),
}


def get_finger_states(landmarks):
    states = {}

    for finger, points in FINGER_POINTS.items():
        a, b, c = points

        angle = calculate_angle(
            landmarks[a],
            landmarks[b],
            landmarks[c]
        )

        states[finger] = {
            "angle": angle,
            "straight": angle > 150
        }

    return states


def calculate_angle(a, b, c):

    ba = (a.x - b.x, a.y - b.y)

    bc = (c.x - b.x, c.y - b.y)

    dot = ba[0] * bc[0] + ba[1] * bc[1]

    len_ba = math.hypot(*ba)
    len_bc = math.hypot(*bc)

    if len_ba == 0 or len_bc == 0:
        return 0

    cosine = dot / (len_ba * len_bc)

    cosine = max(-1, min(1, cosine))

    return math.degrees(math.acos(cosine))


def calculate_angle(a, b, c):
    ba = (a.x - b.x, a.y - b.y)
    bc = (c.x - b.x, c.y - b.y)

    dot = ba[0] * bc[0] + ba[1] * bc[1]

    magnitude_ba = math.hypot(*ba)
    magnitude_bc = math.hypot(*bc)

    if magnitude_ba == 0 or magnitude_bc == 0:
        return 0

    cosine = dot / (magnitude_ba * magnitude_bc)
    cosine = max(-1, min(1, cosine))

    return math.degrees(math.acos(cosine))


def distance(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def is_finger_up(landmarks, tip, pip):
    return landmarks[tip].y < landmarks[pip].y


def recognize_gesture(landmarks):
    states = get_finger_states(landmarks)

    index = states["index"]["straight"]
    middle = states["middle"]["straight"]
    ring = states["ring"]["straight"]
    pinky = states["pinky"]["straight"]

    pinch = distance(landmarks[4], landmarks[8])

    if pinch < 0.05:
        return "PINCH"

    if index and middle and not ring and not pinky:
        return "PEACE"

    if index and middle and ring and pinky:
        return "OPEN PALM"

    if not index and not middle and not ring and not pinky:
        return "FIST"

    if index and not middle and not ring and not pinky:
        return "POINT"
    
    if middle and not index and not ring and not pinky:
        return "MIDDLE FINGER"

    if index and middle and not ring and pinky:
        return "EASTSIDE"
    
    return "UNKNOWN"
