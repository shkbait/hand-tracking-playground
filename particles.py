
import random


class Particle:
    def __init__(self, x, y):
        self.x = float(x)
        self.y = float(y)

        self.vx = random.uniform(-3, 3)
        self.vy = random.uniform(-3, 3)

        self.life = 1.0
        self.radius = random.randint(2, 5)

    def update(self):
        self.x += self.vx
        self.y += self.vy

        self.life -= 0.025

    def draw(self, frame):
        import cv2

        if self.life <= 0:
            return

        color = (
            255,
            int(255 * self.life),
            int(255 * self.life)
        )

        cv2.circle(
            frame,
            (int(self.x), int(self.y)),
            self.radius,
            color,
            -1
        )
