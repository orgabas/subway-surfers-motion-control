import os
import math
import random
import threading
import time
from collections import deque
from statistics import median

import cv2
import mediapipe as mp
import pygame


# ============================================================
# CONFIGURATION
# ============================================================

WIDTH, HEIGHT = 1100, 700
FPS = 60

MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "pose_landmarker_lite.task"
)

CAMERA_INDEX = 0
CALIBRATION_SECONDS = 3.0

# Gesture thresholds: normalized MediaPipe image coordinates.
# Smaller horizontal values = easier lane changes.
LEFT_OFFSET = 0.115
RIGHT_OFFSET = 0.115
HORIZONTAL_REARM = 0.055

# Vertical thresholds. Increase offsets if accidental gestures occur.
JUMP_OFFSET = 0.155
JUMP_RELEASE_OFFSET = 0.075
SQUAT_OFFSET = 0.155
SQUAT_RELEASE_OFFSET = 0.075

# Game physics
START_SPEED = 25.0
MAX_SPEED = 43.0
ACCELERATION = 0.34
GRAVITY = 1550.0
JUMP_VELOCITY = 650.0
SLIDE_DURATION = 0.72

# World / spawn settings
MAX_Z = 100.0
COLLISION_Z = 4.2
SPAWN_INTERVAL_MIN = 1.10
SPAWN_INTERVAL_MAX = 1.55

# Colors
SKY_TOP = (19, 30, 55)
SKY_BOTTOM = (83, 112, 132)
GROUND = (37, 43, 48)
RAIL = (174, 183, 190)
SLEEPER = (85, 91, 96)
WHITE = (245, 247, 250)
YELLOW = (255, 205, 55)
CYAN = (68, 220, 235)
RED = (225, 75, 70)
ORANGE = (255, 145, 55)
GREEN = (90, 220, 140)


# ============================================================
# WEBCAM + MEDIAPIPE CONTROLLER
# Runs independently from the game loop, so inference cannot
# freeze the rendering / physics.
# ============================================================

class PoseController:
    def __init__(self):
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.thread = None

        self.latest_frame = None
        self.status = "STARTING CAMERA"
        self.calibrated = False
        self.action_text = "CALIBRATING"

        self.lane_events = deque()
        self.jump_events = 0
        self.squatting = False

        self.baseline_x = None
        self.baseline_y = None

    def start(self):
        self.thread = threading.Thread(
            target=self._worker,
            name="PoseController",
            daemon=True
        )
        self.thread.start()

    def get_state(self):
        with self.lock:
            events = list(self.lane_events)
            self.lane_events.clear()

            jump_count = self.jump_events
            self.jump_events = 0

            return {
                "frame": self.latest_frame,
                "status": self.status,
                "calibrated": self.calibrated,
                "action": self.action_text,
                "lane_events": events,
                "jump_count": jump_count,
                "squatting": self.squatting,
            }

    def stop(self):
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=2.0)

    def _worker(self):
        cap = None

        try:
            if not os.path.exists(MODEL_PATH):
                raise FileNotFoundError(
                    "pose_landmarker_lite.task was not found beside main.py"
                )

            # CAP_DSHOW often gives more reliable webcam startup on Windows.
            cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap = cv2.VideoCapture(CAMERA_INDEX)

            if not cap.isOpened():
                raise RuntimeError("Could not open webcam")

            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

            BaseOptions = mp.tasks.BaseOptions
            PoseLandmarker = mp.tasks.vision.PoseLandmarker
            PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
            RunningMode = mp.tasks.vision.RunningMode

            options = PoseLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=MODEL_PATH),
                running_mode=RunningMode.VIDEO,
                num_poses=1
            )

            samples_x = []
            samples_y = []
            calibration_start = time.monotonic()

            smooth_x = None
            smooth_y = None

            horizontal_locked = False
            last_lane_event = 0.0

            vertical_state = "STANDING"

            with PoseLandmarker.create_from_options(options) as landmarker:
                while not self.stop_event.is_set():
                    ok, frame = cap.read()
                    if not ok:
                        time.sleep(0.01)
                        continue

                    frame = cv2.flip(frame, 1)
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                    mp_image = mp.Image(
                        image_format=mp.ImageFormat.SRGB,
                        data=rgb
                    )

                    timestamp_ms = time.monotonic_ns() // 1_000_000
                    result = landmarker.detect_for_video(
                        mp_image, timestamp_ms
                    )

                    status = "NO PERSON"
                    action_text = "NO PERSON"
                    lane_event = None
                    jump_event = False
                    squatting = False

                    if result.pose_landmarks:
                        landmarks = result.pose_landmarks[0]
                        nose = landmarks[0]

                        if nose.visibility > 0.55:
                            raw_x = float(nose.x)
                            raw_y = float(nose.y)

                            # Exponential smoothing reduces landmark jitter.
                            if smooth_x is None:
                                smooth_x, smooth_y = raw_x, raw_y
                            else:
                                alpha = 0.38
                                smooth_x = alpha * raw_x + (1 - alpha) * smooth_x
                                smooth_y = alpha * raw_y + (1 - alpha) * smooth_y

                            if self.baseline_x is None:
                                samples_x.append(smooth_x)
                                samples_y.append(smooth_y)

                                elapsed = time.monotonic() - calibration_start
                                status = f"CALIBRATING {max(0, CALIBRATION_SECONDS - elapsed):.1f}s"

                                if elapsed >= CALIBRATION_SECONDS and len(samples_x) >= 12:
                                    self.baseline_x = median(samples_x)
                                    self.baseline_y = median(samples_y)

                                    with self.lock:
                                        self.baseline_x = self.baseline_x
                                        self.baseline_y = self.baseline_y
                                        self.calibrated = True

                            else:
                                dx = smooth_x - self.baseline_x
                                dy = smooth_y - self.baseline_y

                                # Horizontal gestures are edge-triggered:
                                # one movement creates one event, then the
                                # player must return near center to re-arm.
                                now = time.monotonic()

                                if not horizontal_locked:
                                    if dx < -LEFT_OFFSET and now - last_lane_event > 0.22:
                                        lane_event = -1
                                        horizontal_locked = True
                                        last_lane_event = now
                                    elif dx > RIGHT_OFFSET and now - last_lane_event > 0.22:
                                        lane_event = 1
                                        horizontal_locked = True
                                        last_lane_event = now
                                elif abs(dx) < HORIZONTAL_REARM:
                                    horizontal_locked = False

                                # Vertical gestures use hysteresis to avoid
                                # repeated jump triggers while holding a pose.
                                if vertical_state == "STANDING":
                                    if dy < -JUMP_OFFSET:
                                        vertical_state = "JUMPING"
                                        jump_event = True
                                    elif dy > SQUAT_OFFSET:
                                        vertical_state = "SQUATTING"
                                elif vertical_state == "JUMPING":
                                    if dy > -JUMP_RELEASE_OFFSET:
                                        vertical_state = "STANDING"
                                elif vertical_state == "SQUATTING":
                                    if dy < SQUAT_RELEASE_OFFSET:
                                        vertical_state = "STANDING"

                                squatting = vertical_state == "SQUATTING"
                                status = "TRACKING"
                                action_text = (
                                    f"{vertical_state} | "
                                    f"{'LEFT' if dx < -LEFT_OFFSET else 'RIGHT' if dx > RIGHT_OFFSET else 'CENTER'}"
                                )

                    # Draw a tiny diagnostic overlay into the webcam preview.
                    if self.baseline_x is not None:
                        h, w = frame.shape[:2]
                        cv2.line(
                            frame,
                            (int((self.baseline_x - LEFT_OFFSET) * w), 0),
                            (int((self.baseline_x - LEFT_OFFSET) * w), h),
                            (255, 0, 255), 1
                        )
                        cv2.line(
                            frame,
                            (int((self.baseline_x + RIGHT_OFFSET) * w), 0),
                            (int((self.baseline_x + RIGHT_OFFSET) * w), h),
                            (255, 0, 255), 1
                        )
                        cv2.line(
                            frame,
                            (0, int(self.baseline_y * h)),
                            (w, int(self.baseline_y * h)),
                            (255, 255, 255), 1
                        )

                    with self.lock:
                        self.latest_frame = frame
                        self.status = status
                        self.action_text = action_text
                        self.squatting = squatting

                        if lane_event is not None:
                            self.lane_events.append(lane_event)

                        if jump_event:
                            self.jump_events += 1

        except Exception as exc:
            with self.lock:
                self.status = f"CAMERA ERROR: {exc}"
                self.action_text = "KEYBOARD MODE"

        finally:
            if cap is not None:
                cap.release()


# ============================================================
# GAME OBJECTS AND PHYSICS
# ============================================================

class WorldObject:
    def __init__(self, kind, lane, z):
        self.kind = kind
        self.lane = lane
        self.z = z
        self.checked = False
        self.collected = False


class RunnerGame:
    def __init__(self):
        self.reset()

    def reset(self):
        self.lane = 0
        self.player_x = float(self.lane)

        self.jump_y = 0.0
        self.jump_velocity = 0.0
        self.sliding_time = 0.0

        self.objects = []
        self.speed = START_SPEED
        self.distance = 0.0
        self.score = 0
        self.coins = 0

        self.spawn_timer = 0.8
        self.running = True
        self.game_over = False
        self.started_at = time.monotonic()

        self.flash_timer = 0.0
        self.message = ""

    def change_lane(self, direction):
        if self.game_over:
            return

        self.lane = max(-1, min(1, self.lane + direction))

    def jump(self):
        if self.game_over:
            return

        if self.jump_y <= 0.1 and self.sliding_time <= 0:
            self.jump_velocity = JUMP_VELOCITY

    def slide(self):
        if self.game_over:
            return

        if self.jump_y <= 3:
            self.sliding_time = SLIDE_DURATION

    def spawn_object(self):
        lane = random.choice([-1, 0, 1])
        roll = random.random()

        if roll < 0.34:
            kind = "train"
        elif roll < 0.67:
            kind = "hurdle"
        else:
            kind = "overhead"

        self.objects.append(WorldObject(kind, lane, MAX_Z))

        # Coin line in another lane or sometimes the same lane.
        if random.random() < 0.72:
            coin_lane = random.choice([-1, 0, 1])
            for i in range(4):
                self.objects.append(
                    WorldObject("coin", coin_lane, MAX_Z + 7 + i * 5)
                )

    def update(self, dt):
        if self.game_over:
            return

        dt = min(dt, 0.035)

        self.speed = min(MAX_SPEED, self.speed + ACCELERATION * dt)
        self.distance += self.speed * dt
        self.score = int(self.distance * 2) + self.coins * 25

        # Smooth lateral movement between lane centers.
        self.player_x += (self.lane - self.player_x) * min(1.0, dt * 13.0)

        # Jump physics in pixels.
        if self.jump_y > 0 or self.jump_velocity > 0:
            self.jump_y += self.jump_velocity * dt
            self.jump_velocity -= GRAVITY * dt

            if self.jump_y <= 0:
                self.jump_y = 0
                self.jump_velocity = 0

        if self.sliding_time > 0:
            self.sliding_time = max(0.0, self.sliding_time - dt)

        self.flash_timer = max(0.0, self.flash_timer - dt)

        self.spawn_timer -= dt
        if self.spawn_timer <= 0:
            self.spawn_object()
            interval = random.uniform(SPAWN_INTERVAL_MIN, SPAWN_INTERVAL_MAX)
            # Spawn intervals tighten slightly as speed increases.
            self.spawn_timer = interval * (START_SPEED / self.speed) ** 0.25

        for obj in self.objects:
            obj.z -= self.speed * dt

            if obj.kind == "coin" and not obj.collected:
                if obj.z < 5.0 and obj.z > -1.0:
                    if abs(self.player_x - obj.lane) < 0.42:
                        obj.collected = True
                        self.coins += 1
                        self.score += 25

            if (
                obj.kind != "coin"
                and not obj.checked
                and obj.z <= COLLISION_Z
            ):
                obj.checked = True

                if abs(self.player_x - obj.lane) < 0.48:
                    hit = False

                    if obj.kind == "train":
                        hit = True
                    elif obj.kind == "hurdle":
                        hit = self.jump_y < 78
                    elif obj.kind == "overhead":
                        hit = self.sliding_time <= 0

                    if hit:
                        self.game_over = True
                        self.flash_timer = 0.35
                        self.message = "CRASH!"

        self.objects = [
            obj for obj in self.objects
            if obj.z > -8 and not obj.collected
        ]


# ============================================================
# PSEUDO-3D RENDERER
# ============================================================

class GameRenderer:
    def __init__(self, screen):
        self.screen = screen
        self.font = pygame.font.SysFont("arial", 25, bold=True)
        self.small_font = pygame.font.SysFont("arial", 17)
        self.big_font = pygame.font.SysFont("arial", 62, bold=True)
        self.title_font = pygame.font.SysFont("arial", 30, bold=True)

    def text(self, value, x, y, color=WHITE, font=None, center=False):
        font = font or self.font
        surface = font.render(str(value), True, color)
        rect = surface.get_rect()
        if center:
            rect.center = (int(x), int(y))
        else:
            rect.topleft = (int(x), int(y))
        self.screen.blit(surface, rect)

    def project(self, lane, z):
        # z=MAX_Z is near the horizon; z=0 is at the player.
        depth = max(0.0, min(1.0, 1.0 - z / MAX_Z))
        curve = depth ** 1.55

        horizon_y = 175
        y = horizon_y + curve * 500

        track_half = 38 + curve * 330
        lane_x = WIDTH / 2 + lane * track_half * 0.57

        scale = 0.18 + curve * 1.12
        return lane_x, y, scale, curve

    def draw_background(self, game):
        # Vertical sky gradient.
        for y in range(HEIGHT):
            t = y / HEIGHT
            color = tuple(
                int(SKY_TOP[i] * (1 - t) + SKY_BOTTOM[i] * t)
                for i in range(3)
            )
            pygame.draw.line(self.screen, color, (0, y), (WIDTH, y))

        horizon = 175
        pygame.draw.rect(
            self.screen, GROUND,
            (0, horizon, WIDTH, HEIGHT - horizon)
        )

        # Distant skyline / industrial silhouettes.
        skyline_rng = random.Random(8)
        x = 0
        while x < WIDTH:
            bw = skyline_rng.randint(35, 85)
            bh = skyline_rng.randint(35, 115)
            color = skyline_rng.choice([
                (45, 59, 70), (51, 65, 75), (59, 71, 79)
            ])
            pygame.draw.rect(
                self.screen, color,
                (x, horizon - bh, bw, bh)
            )
            x += bw + skyline_rng.randint(4, 12)

        # Track bed trapezoid.
        pygame.draw.polygon(
            self.screen, (48, 52, 55),
            [(WIDTH // 2 - 42, horizon),
             (WIDTH // 2 + 42, horizon),
             (WIDTH // 2 + 365, HEIGHT),
             (WIDTH // 2 - 365, HEIGHT)]
        )

        # Track outer edges and lane separators.
        for offset in [-1.0, -0.333, 0.333, 1.0]:
            top_x = WIDTH / 2 + offset * 42
            bottom_x = WIDTH / 2 + offset * 365
            pygame.draw.line(
                self.screen, (112, 119, 124),
                (int(top_x), horizon),
                (int(bottom_x), HEIGHT), 3
            )

        # Rails: six rails, two per lane.
        for lane_center in [-0.66, 0, 0.66]:
            for rail_offset in [-0.16, 0.16]:
                top_x = WIDTH / 2 + (lane_center + rail_offset) * 42
                bottom_x = WIDTH / 2 + (lane_center + rail_offset) * 365
                pygame.draw.line(
                    self.screen, RAIL,
                    (int(top_x), horizon),
                    (int(bottom_x), HEIGHT), 4
                )
                pygame.draw.line(
                    self.screen, (70, 76, 80),
                    (int(top_x + 3), horizon),
                    (int(bottom_x + 3), HEIGHT), 1
                )

        # Moving sleepers, projected from world distance.
        offset = (game.distance * 1.25) % 8
        z = offset
        while z < MAX_Z:
            depth = 1.0 - z / MAX_Z
            curve = depth ** 1.55
            y = horizon + curve * 500
            half = 40 + curve * 330
            thickness = max(1, int(1 + curve * 7))
            pygame.draw.line(
                self.screen, SLEEPER,
                (int(WIDTH / 2 - half), int(y)),
                (int(WIDTH / 2 + half), int(y)),
                thickness
            )
            z += 8

        # Side poles / overhead cables for speed and depth.
        for z in range(8, 101, 12):
            _, y, scale, curve = self.project(0, z)
            if y < horizon + 4:
                continue
            left_x = WIDTH / 2 - (48 + curve * 390)
            right_x = WIDTH / 2 + (48 + curve * 390)
            pole_h = 90 * scale
            pole_w = max(2, int(5 * scale))
            color = (72, 81, 87)
            pygame.draw.rect(
                self.screen, color,
                (int(left_x), int(y - pole_h), pole_w, int(pole_h))
            )
            pygame.draw.rect(
                self.screen, color,
                (int(right_x), int(y - pole_h), pole_w, int(pole_h))
            )

    def draw_train(self, lane, z):
        x, y, scale, curve = self.project(lane, z)
        width = int(100 * scale)
        height = int(175 * scale)
        rect = pygame.Rect(
            int(x - width / 2),
            int(y - height),
            max(2, width),
            max(2, height)
        )

        pygame.draw.rect(self.screen, (24, 34, 48), rect, border_radius=max(2, int(8 * scale)))
        pygame.draw.rect(
            self.screen, (65, 117, 153),
            (rect.x + int(7 * scale), rect.y + int(9 * scale),
             max(1, rect.width - int(14 * scale)),
             max(1, int(48 * scale))),
            border_radius=max(1, int(5 * scale))
        )

        # Front windows.
        window_w = max(1, int(25 * scale))
        window_h = max(1, int(32 * scale))
        pygame.draw.rect(
            self.screen, (139, 205, 224),
            (int(x - 31 * scale), int(y - height + 16 * scale),
             window_w, window_h),
            border_radius=max(1, int(3 * scale))
        )
        pygame.draw.rect(
            self.screen, (139, 205, 224),
            (int(x + 6 * scale), int(y - height + 16 * scale),
             window_w, window_h),
            border_radius=max(1, int(3 * scale))
        )

        pygame.draw.rect(
            self.screen, (205, 213, 218),
            (rect.x, rect.bottom - max(2, int(13 * scale)),
             rect.width, max(2, int(13 * scale)))
        )
        pygame.draw.rect(
            self.screen, (12, 17, 24), rect, max(1, int(3 * scale)),
            border_radius=max(2, int(8 * scale))
        )

    def draw_hurdle(self, lane, z):
        x, y, scale, _ = self.project(lane, z)
        width = int(84 * scale)
        height = int(42 * scale)
        rect = pygame.Rect(
            int(x - width / 2),
            int(y - height),
            max(2, width),
            max(2, height)
        )
        pygame.draw.rect(self.screen, (183, 91, 43), rect, border_radius=max(2, int(5 * scale)))
        pygame.draw.rect(
            self.screen, (255, 178, 73),
            (rect.x, rect.y, rect.width, max(2, int(8 * scale)))
        )
        pygame.draw.rect(self.screen, (55, 42, 34), rect, max(1, int(2 * scale)), border_radius=max(2, int(5 * scale)))

    def draw_overhead(self, lane, z):
        x, y, scale, _ = self.project(lane, z)
        width = int(104 * scale)
        post_h = int(105 * scale)
        bar_h = max(3, int(17 * scale))
        top_y = int(y - post_h)

        pygame.draw.rect(
            self.screen, (205, 68, 57),
            (int(x - width / 2), top_y, max(2, width), bar_h),
            border_radius=max(1, int(4 * scale))
        )
        post_w = max(2, int(9 * scale))
        pygame.draw.rect(
            self.screen, (126, 54, 49),
            (int(x - width / 2), top_y, post_w, post_h)
        )
        pygame.draw.rect(
            self.screen, (126, 54, 49),
            (int(x + width / 2 - post_w), top_y, post_w, post_h)
        )
        pygame.draw.rect(
            self.screen, (245, 195, 91),
            (int(x - width / 2), top_y, max(2, width), bar_h),
            max(1, int(2 * scale))
        )

    def draw_coin(self, lane, z):
        x, y, scale, _ = self.project(lane, z)
        radius = max(2, int(12 * scale))
        center = (int(x), int(y - 35 * scale))
        pygame.draw.circle(self.screen, (130, 88, 17), center, radius + 2)
        pygame.draw.circle(self.screen, YELLOW, center, radius)
        pygame.draw.circle(
            self.screen, (255, 239, 151),
            center, max(1, int(radius * 0.55)), 2
        )

    def draw_player(self, game):
        # The runner stays near the camera; only lane and jump height change.
        x = WIDTH / 2 + game.player_x * 205
        ground_y = HEIGHT - 88
        y = ground_y - game.jump_y

        sliding = game.sliding_time > 0
        body_color = (35, 43, 55)
        accent = (55, 210, 220)

        if sliding:
            # Low, stretched silhouette.
            pygame.draw.ellipse(
                self.screen, (20, 25, 30),
                (int(x - 45), int(y - 22), 90, 24)
            )
            pygame.draw.circle(
                self.screen, (242, 190, 148),
                (int(x + 28), int(y - 20)), 15
            )
            pygame.draw.line(
                self.screen, body_color,
                (int(x - 25), int(y - 15)),
                (int(x + 20), int(y - 20)), 18
            )
            pygame.draw.line(
                self.screen, accent,
                (int(x - 18), int(y - 8)),
                (int(x + 22), int(y - 13)), 5
            )
        else:
            # Simple readable runner with head, torso, arms and animated legs.
            phase = time.monotonic() * (11 + game.speed * 0.22)
            leg_swing = math.sin(phase) * 19
            arm_swing = math.sin(phase + math.pi) * 13

            # Shadow moves with the player but stays on the ground.
            pygame.draw.ellipse(
                self.screen, (20, 24, 27),
                (int(x - 29), ground_y - 4, 58, 13)
            )

            # Legs
            hip = (int(x), int(y - 37))
            left_foot = (int(x - 13 + leg_swing), int(y - 3))
            right_foot = (int(x + 13 - leg_swing), int(y - 3))
            pygame.draw.line(self.screen, body_color, hip, left_foot, 12)
            pygame.draw.line(self.screen, body_color, hip, right_foot, 12)
            pygame.draw.line(self.screen, accent, hip, left_foot, 4)
            pygame.draw.line(self.screen, accent, hip, right_foot, 4)

            # Torso
            pygame.draw.line(
                self.screen, body_color,
                (int(x), int(y - 83)),
                (int(x), int(y - 36)), 22
            )
            pygame.draw.line(
                self.screen, accent,
                (int(x), int(y - 78)),
                (int(x), int(y - 43)), 7
            )

            # Arms
            shoulder = (int(x), int(y - 72))
            pygame.draw.line(
                self.screen, body_color, shoulder,
                (int(x - 27 - arm_swing), int(y - 43)), 10
            )
            pygame.draw.line(
                self.screen, body_color, shoulder,
                (int(x + 27 + arm_swing), int(y - 43)), 10
            )

            # Head
            pygame.draw.circle(
                self.screen, (242, 190, 148),
                (int(x), int(y - 103)), 17
            )
            pygame.draw.arc(
                self.screen, (42, 34, 30),
                (int(x - 17), int(y - 120), 34, 30),
                math.pi, math.tau, 5
            )

        # Small landing dust when jumping.
        if game.jump_y > 10:
            pygame.draw.ellipse(
                self.screen, (170, 180, 185),
                (int(x - 25), ground_y - 4, 50, 8), 1
            )

    def draw_hud(self, game, controller_state):
        # Top translucent panels.
        panel = pygame.Surface((WIDTH, 78), pygame.SRCALPHA)
        panel.fill((8, 13, 23, 185))
        self.screen.blit(panel, (0, 0))

        self.text("TRACK RUNNER", 24, 12, CYAN, self.title_font)
        self.text(f"SCORE  {game.score:06d}", 360, 12, WHITE)
        self.text(f"COINS  {game.coins}", 590, 12, YELLOW)
        self.text(f"SPEED  {game.speed:04.1f}", 760, 12, WHITE)

        lane_names = {-1: "LEFT", 0: "CENTER", 1: "RIGHT"}
        self.text(
            f"LANE: {lane_names[game.lane]}",
            930, 15, GREEN, self.small_font
        )

        # Webcam preview.
        frame = controller_state["frame"]
        if frame is not None:
            preview = cv2.resize(frame, (192, 144))
            preview = cv2.cvtColor(preview, cv2.COLOR_BGR2RGB)
            preview_surface = pygame.surfarray.make_surface(
                preview.swapaxes(0, 1)
            )
            self.screen.blit(preview_surface, (18, 535))
            pygame.draw.rect(
                self.screen, WHITE, (18, 535, 192, 144), 2
            )

        status = controller_state["status"]
        self.text(status[:27], 225, 550, GREEN if status == "TRACKING" else YELLOW, self.small_font)
        self.text(controller_state["action"], 225, 575, WHITE, self.small_font)
        self.text("A/D or LEFT/RIGHT: lane", 225, 610, WHITE, self.small_font)
        self.text("W/UP: jump     S/DOWN: slide", 225, 633, WHITE, self.small_font)

    def draw(self, game, controller_state):
        self.draw_background(game)

        # Objects farther away are drawn first.
        for obj in sorted(game.objects, key=lambda item: item.z, reverse=True):
            if obj.z > MAX_Z + 20:
                continue

            if obj.kind == "train":
                self.draw_train(obj.lane, obj.z)
            elif obj.kind == "hurdle":
                self.draw_hurdle(obj.lane, obj.z)
            elif obj.kind == "overhead":
                self.draw_overhead(obj.lane, obj.z)
            elif obj.kind == "coin":
                self.draw_coin(obj.lane, obj.z)

        self.draw_player(game)
        self.draw_hud(game, controller_state)

        if not controller_state["calibrated"]:
            self.draw_center_panel(
                "STAND STILL",
                "Calibrating your normal head position...",
                YELLOW
            )

        if game.game_over:
            self.draw_center_panel(
                "GAME OVER",
                f"Score: {game.score}    Coins: {game.coins}    Press R to restart",
                RED
            )

    def draw_center_panel(self, title, subtitle, color):
        overlay = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 115))
        self.screen.blit(overlay, (0, 0))

        panel = pygame.Rect(190, 245, WIDTH - 380, 190)
        pygame.draw.rect(
            self.screen, (13, 21, 33), panel, border_radius=18
        )
        pygame.draw.rect(
            self.screen, color, panel, 3, border_radius=18
        )

        self.text(title, WIDTH / 2, 300, color, self.big_font, center=True)
        self.text(
            subtitle, WIDTH / 2, 365, WHITE,
            self.small_font, center=True
        )


# ============================================================
# MAIN
# ============================================================

def main():
    pygame.init()
    pygame.display.set_caption("Track Runner - Body Control")
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    clock = pygame.time.Clock()

    controller = PoseController()
    controller.start()

    game = RunnerGame()
    renderer = GameRenderer(screen)

    last_time = time.perf_counter()
    last_controller_state = {
        "frame": None,
        "status": "STARTING CAMERA",
        "calibrated": False,
        "action": "CALIBRATING",
        "lane_events": [],
        "jump_count": 0,
        "squatting": False,
    }

    try:
        while True:
            now = time.perf_counter()
            dt = now - last_time
            last_time = now

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return

                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        return

                    if event.key == pygame.K_r and game.game_over:
                        game.reset()

                    # Keyboard controls are kept for testing without webcam.
                    if event.key in (pygame.K_LEFT, pygame.K_a):
                        game.change_lane(-1)
                    elif event.key in (pygame.K_RIGHT, pygame.K_d):
                        game.change_lane(1)
                    elif event.key in (pygame.K_UP, pygame.K_w, pygame.K_SPACE):
                        game.jump()
                    elif event.key in (pygame.K_DOWN, pygame.K_s):
                        game.slide()

            last_controller_state = controller.get_state()

            if last_controller_state["calibrated"] and not game.game_over:
                for direction in last_controller_state["lane_events"]:
                    game.change_lane(direction)

                for _ in range(last_controller_state["jump_count"]):
                    game.jump()

                if last_controller_state["squatting"]:
                    game.slide()

            if last_controller_state["calibrated"]:
                game.update(dt)

            renderer.draw(game, last_controller_state)
            pygame.display.flip()
            clock.tick(FPS)

    finally:
        controller.stop()
        pygame.quit()


if __name__ == "__main__":
    main()
