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
CALIBRATION_SECONDS = 2.0

# Gesture thresholds: normalized MediaPipe image coordinates.
# Smaller horizontal values = easier lane changes.
LEFT_OFFSET = 0.090
RIGHT_OFFSET = 0.090
# Vertical thresholds. Increase offsets if accidental gestures occur.
JUMP_OFFSET = 0.130
JUMP_RELEASE_OFFSET = 0.060
SQUAT_OFFSET = 0.130
SQUAT_RELEASE_OFFSET = 0.060

# Game physics
START_SPEED = 25.0
MAX_SPEED = 43.0
ACCELERATION = 0.34
GRAVITY = 1850.0
JUMP_VELOCITY = 790.0
SLIDE_DURATION = 0.86
LANE_SPRING = 155.0
LANE_DAMPING = 24.9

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
    """Low-latency nose-gesture controller running outside the game loop."""

    def __init__(self):
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.thread = None

        self.latest_frame = None
        self.status = "STARTING CAMERA"
        self.calibrated = False
        self.action_text = "CALIBRATING"

        # Timestamped event queues bridge the camera thread and game loop.
        # A slightly longer lifetime prevents valid commands being dropped
        # during a brief frame-rate or inference spike.
        self.jump_events = deque(maxlen=4)
        self.lane_target = 0  # -1 = left, 0 = center, 1 = right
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
            jump_count = sum(
                1 for stamp in self.jump_events
                if time.monotonic() - stamp <= 0.60
            )
            self.jump_events.clear()

            return {
                "frame": self.latest_frame,
                "status": self.status,
                "calibrated": self.calibrated,
                "action": self.action_text,
                "lane_target": self.lane_target,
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
                    "pose_landmarker_lite.task was not found beside game.py"
                )

            # Request a small, fresh frame to keep inference latency low.
            cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap.release()
                cap = cv2.VideoCapture(CAMERA_INDEX)
            if not cap.isOpened():
                raise RuntimeError("Could not open webcam")

            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_FPS, 30)

            BaseOptions = mp.tasks.BaseOptions
            PoseLandmarker = mp.tasks.vision.PoseLandmarker
            PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
            RunningMode = mp.tasks.vision.RunningMode

            options = PoseLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=MODEL_PATH),
                running_mode=RunningMode.VIDEO,
                num_poses=1,
                min_pose_detection_confidence=0.45,
                min_pose_presence_confidence=0.45,
                min_tracking_confidence=0.45,
            )

            samples_x, samples_y = [], []
            calibration_start = None
            smooth_x = smooth_y = None
            last_valid_pose_time = 0.0
            lane_target = 0

            vertical_state = "STANDING"
            last_timestamp_ms = 0

            with PoseLandmarker.create_from_options(options) as landmarker:
                while not self.stop_event.is_set():
                    ok, frame = cap.read()
                    if not ok:
                        time.sleep(0.004)
                        continue

                    frame = cv2.flip(frame, 1)
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    mp_image = mp.Image(
                        image_format=mp.ImageFormat.SRGB,
                        data=rgb
                    )

                    timestamp_ms = max(
                        last_timestamp_ms + 1,
                        time.monotonic_ns() // 1_000_000
                    )
                    last_timestamp_ms = timestamp_ms
                    result = landmarker.detect_for_video(mp_image, timestamp_ms)

                    now = time.monotonic()
                    status = "NO PERSON"
                    action_text = "NO PERSON"
                    jump_event = False
                    squatting = False
                    nose_point = None

                    if result.pose_landmarks:
                        nose = result.pose_landmarks[0][0]
                        if nose.visibility > 0.42:
                            raw_x = float(nose.x)
                            raw_y = float(nose.y)
                            last_valid_pose_time = now

                            if smooth_x is None:
                                smooth_x, smooth_y = raw_x, raw_y
                            else:
                                # Fast adaptive EMA: responsive during movement,
                                # but still dampens small camera/landmark jitter.
                                dx_raw = abs(raw_x - smooth_x)
                                dy_raw = abs(raw_y - smooth_y)
                                motion = max(dx_raw, dy_raw)
                                alpha = min(0.92, max(0.68, 0.68 + motion * 4.5))
                                smooth_x += alpha * (raw_x - smooth_x)
                                smooth_y += alpha * (raw_y - smooth_y)

                            nose_point = (int(smooth_x * frame.shape[1]),
                                          int(smooth_y * frame.shape[0]))

                            if self.baseline_x is None:
                                if calibration_start is None:
                                    calibration_start = now
                                samples_x.append(smooth_x)
                                samples_y.append(smooth_y)
                                elapsed = now - calibration_start
                                status = (
                                    f"CALIBRATING "
                                    f"{max(0.0, CALIBRATION_SECONDS - elapsed):.1f}s"
                                )

                                if elapsed >= CALIBRATION_SECONDS and len(samples_x) >= 15:
                                    baseline_x = median(samples_x[-90:])
                                    baseline_y = median(samples_y[-90:])
                                    with self.lock:
                                        self.baseline_x = baseline_x
                                        self.baseline_y = baseline_y
                                        self.calibrated = True
                            else:
                                dx = smooth_x - self.baseline_x
                                dy = smooth_y - self.baseline_y

                                # Absolute-position lane control:
                                # head left  -> left lane (-1)
                                # head center -> center lane (0)
                                # head right -> right lane (+1)
                                # No edge detection, lock, re-arm or event queue.
                                if dx <= -LEFT_OFFSET:
                                    lane_target = -1
                                elif dx >= RIGHT_OFFSET:
                                    lane_target = 1
                                else:
                                    lane_target = 0

                                # Nose up = jump; nose down = continuous forward roll.
                                if vertical_state == "STANDING":
                                    if dy <= -JUMP_OFFSET:
                                        vertical_state = "JUMPING"
                                        jump_event = True
                                    elif dy >= SQUAT_OFFSET:
                                        vertical_state = "ROLLING"
                                elif vertical_state == "JUMPING":
                                    if dy >= -JUMP_RELEASE_OFFSET:
                                        vertical_state = "STANDING"
                                elif vertical_state == "ROLLING":
                                    if dy <= SQUAT_RELEASE_OFFSET:
                                        vertical_state = "STANDING"

                                squatting = vertical_state == "ROLLING"
                                status = "TRACKING"
                                horizontal_label = {
                                    -1: "LEFT LANE",
                                    0: "CENTER LANE",
                                    1: "RIGHT LANE",
                                }[lane_target]
                                action_text = f"{vertical_state} | {horizontal_label}"

                    # If the player leaves the camera, release held actions
                    # and return the horizontal target to the center lane.
                    if now - last_valid_pose_time > 0.25:
                        squatting = False
                        vertical_state = "STANDING"
                        lane_target = 0

                    baseline_x = self.baseline_x
                    baseline_y = self.baseline_y
                    if baseline_x is not None and baseline_y is not None:
                        h, w = frame.shape[:2]

                        # Four gesture boundaries around the calibrated nose position:
                        # left/right = lane changes, up/down = jump/slide.
                        left_line = int((baseline_x - LEFT_OFFSET) * w)
                        right_line = int((baseline_x + RIGHT_OFFSET) * w)
                        top_line = int((baseline_y - JUMP_OFFSET) * h)
                        bottom_line = int((baseline_y + SQUAT_OFFSET) * h)

                        # Horizontal movement boundaries.
                        cv2.line(frame, (left_line, 0), (left_line, h),
                                 (255, 0, 255), 2)
                        cv2.line(frame, (right_line, 0), (right_line, h),
                                 (255, 0, 255), 2)

                        # Vertical movement boundaries.
                        cv2.line(frame, (0, top_line), (w, top_line),
                                 (0, 200, 255), 2)
                        cv2.line(frame, (0, bottom_line), (w, bottom_line),
                                 (0, 200, 255), 2)

                    # Live nose marker (smoothed coordinates used by the controller).
                    if nose_point is not None:
                        cv2.circle(frame, nose_point, 7, (0, 255, 0), -1)
                        cv2.circle(frame, nose_point, 11, (255, 255, 255), 2)

                    with self.lock:
                        self.latest_frame = frame
                        self.status = status
                        self.action_text = action_text
                        self.squatting = squatting
                        self.lane_target = lane_target
                        if jump_event:
                            self.jump_events.append(now)

        except Exception as exc:
            with self.lock:
                self.status = f"CAMERA ERROR: {exc}"
                self.action_text = "KEYBOARD MODE"
                self.squatting = False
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
        # A train occupies a variable distance along the rails, not just one point.
        self.length = random.choice((18.0, 26.0, 34.0, 42.0)) if kind == "train" else 0.0


class RunnerGame:
    def __init__(self):
        self.selected_character = None
        self.started = False
        self.reset()

    def reset(self):
        self.lane = 0
        self.player_x = float(self.lane)
        self.lane_velocity = 0.0

        self.jump_y = 0.0
        self.jump_velocity = 0.0
        self.sliding_time = 0.0  # active roll window
        self.roll_started_at = None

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
        if self.game_over or direction not in (-1, 1):
            return False

        previous_lane = self.lane
        self.lane = max(-1, min(1, self.lane + direction))
        return self.lane != previous_lane

    def set_lane(self, target_lane):
        """Set an absolute lane target from the webcam's head position."""
        if self.game_over or target_lane not in (-1, 0, 1):
            return False

        changed = self.lane != target_lane
        self.lane = target_lane
        return changed

    def jump(self):
        if self.game_over:
            return

        if self.jump_y <= 0.1 and self.sliding_time <= 0:
            self.jump_y = 0.0
            self.jump_velocity = JUMP_VELOCITY

    def roll(self):
        """Trigger a forward roll; holding the gesture keeps the roll looping."""
        if self.game_over:
            return

        if self.jump_y <= 3:
            if self.sliding_time <= 0.0:
                self.roll_started_at = time.monotonic()
            self.sliding_time = max(self.sliding_time, SLIDE_DURATION)

    def slide(self):
        # Backward-compatible alias for keyboard/controller call sites.
        self.roll()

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
        if not self.started or self.game_over:
            return

        dt = min(dt, 0.033)

        self.speed = min(MAX_SPEED, self.speed + ACCELERATION * dt)
        self.distance += self.speed * dt
        self.score = int(self.distance * 2) + self.coins * 25

        # Spring-damper lane movement: quick response without abrupt snapping.
        lateral_error = self.lane - self.player_x
        lateral_acceleration = (
            LANE_SPRING * lateral_error
            - LANE_DAMPING * self.lane_velocity
        )
        self.lane_velocity += lateral_acceleration * dt
        self.lane_velocity = max(-7.0, min(7.0, self.lane_velocity))
        self.player_x += self.lane_velocity * dt
        self.player_x = max(-1.08, min(1.08, self.player_x))
        if abs(lateral_error) < 0.004 and abs(self.lane_velocity) < 0.025:
            self.player_x = float(self.lane)
            self.lane_velocity = 0.0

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
            # Perspective acceleration: objects travel faster through the
            # foreground than they do near the horizon.
            depth = max(0.0, min(1.0, 1.0 - obj.z / MAX_Z))
            perspective_speed = 0.72 + 1.38 * (depth ** 1.35)
            obj.z -= self.speed * perspective_speed * dt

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
            if obj.z > 0.0 and not obj.collected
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
        self.label_font = pygame.font.SysFont("arial", 14, bold=True)
        self.huge_font = pygame.font.SysFont("arial", 76, bold=True)
        self.coin_font = pygame.font.SysFont("arial", 14, bold=True)
        self._background = self._build_background()
        self._panel_cache = {}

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

    def _build_background(self):
        """Create the static atmospheric city layer once, not every frame."""
        surface = pygame.Surface((WIDTH, HEIGHT)).convert()
        top = (9, 20, 52)
        bottom = (105, 139, 158)
        for y in range(HEIGHT):
            t = y / max(1, HEIGHT - 1)
            # A slightly curved gradient gives the sky more depth.
            t = t ** 0.82
            color = tuple(int(top[i] * (1 - t) + bottom[i] * t) for i in range(3))
            pygame.draw.line(surface, color, (0, y), (WIDTH, y))

        # Warm horizon glow and a distant sun behind the skyline.
        glow = pygame.Surface((WIDTH, 330), pygame.SRCALPHA)
        for radius, alpha in ((220, 7), (165, 11), (112, 18), (62, 28)):
            pygame.draw.circle(glow, (255, 145, 92, alpha),
                               (WIDTH // 2, 205), radius)
        surface.blit(glow, (0, 0))
        pygame.draw.circle(surface, (255, 158, 111), (WIDTH // 2, 164), 31)
        pygame.draw.circle(surface, (255, 213, 160), (WIDTH // 2, 164), 22)

        horizon = 184
        rng = random.Random(21)
        x = -8
        while x < WIDTH + 8:
            bw = rng.randint(34, 82)
            bh = rng.randint(42, 142)
            base = rng.choice([(23, 39, 67), (29, 48, 77), (36, 57, 82), (43, 62, 83)])
            rect = pygame.Rect(x, horizon - bh, bw, bh + 5)
            pygame.draw.rect(surface, base, rect)
            pygame.draw.line(surface, (57, 75, 91), rect.topleft, rect.topright, 2)
            # Tiny illuminated windows make the skyline read as a city.
            for wy in range(rect.y + 10, rect.bottom - 5, 13):
                for wx in range(rect.x + 7, rect.right - 5, 12):
                    if rng.random() < 0.43:
                        c = rng.choice([(255, 190, 104), (105, 220, 231), (255, 126, 117), (177, 211, 255)])
                        pygame.draw.rect(surface, c, (wx, wy, 4, 6))
            x += bw + rng.randint(3, 10)

        # Atmospheric haze softens the transition from skyline to track.
        haze = pygame.Surface((WIDTH, 100), pygame.SRCALPHA)
        haze.fill((154, 190, 207, 48))
        surface.blit(haze, (0, horizon - 4))
        return surface

    def _draw_rail(self, top_x, bottom_x, horizon, color=(166, 185, 197)):
        pygame.draw.line(self.screen, (16, 25, 34),
                         (int(top_x + 5), horizon), (int(bottom_x + 5), HEIGHT), 9)
        pygame.draw.line(self.screen, (72, 91, 105),
                         (int(top_x + 2), horizon), (int(bottom_x + 2), HEIGHT), 7)
        pygame.draw.line(self.screen, color,
                         (int(top_x), horizon), (int(bottom_x), HEIGHT), 4)
        pygame.draw.line(self.screen, (226, 237, 241),
                         (int(top_x - 1), horizon), (int(bottom_x - 1), HEIGHT), 1)

    def draw_background(self, game):
        self.screen.blit(self._background, (0, 0))
        horizon = 184
        pygame.draw.rect(self.screen, (22, 31, 47), (0, horizon, WIDTH, HEIGHT - horizon))

        # Trackside terrain: layered grass, compacted soil and gravel shoulders.
        left_edge = [(0, horizon), (WIDTH // 2 - 43, horizon),
                     (WIDTH // 2 - 380, HEIGHT), (0, HEIGHT)]
        right_edge = [(WIDTH // 2 + 43, horizon), (WIDTH, horizon),
                      (WIDTH, HEIGHT), (WIDTH // 2 + 380, HEIGHT)]
        pygame.draw.polygon(self.screen, (65, 78, 66), left_edge)
        pygame.draw.polygon(self.screen, (65, 78, 66), right_edge)
        pygame.draw.polygon(self.screen, (92, 83, 66), [
            (0, horizon + 16), (WIDTH // 2 - 53, horizon + 16),
            (WIDTH // 2 - 420, HEIGHT), (0, HEIGHT)])
        pygame.draw.polygon(self.screen, (92, 83, 66), [
            (WIDTH // 2 + 53, horizon + 16), (WIDTH, horizon + 16),
            (WIDTH, HEIGHT), (WIDTH // 2 + 420, HEIGHT)])
        # Narrow grassy verges at the outside edges add a readable ground plane.
        pygame.draw.polygon(self.screen, (49, 91, 63), [
            (0, horizon), (WIDTH // 2 - 65, horizon),
            (WIDTH // 2 - 435, HEIGHT), (0, HEIGHT)])
        pygame.draw.polygon(self.screen, (49, 91, 63), [
            (WIDTH // 2 + 65, horizon), (WIDTH, horizon),
            (WIDTH, HEIGHT), (WIDTH // 2 + 435, HEIGHT)])
        pygame.draw.polygon(self.screen, (67, 73, 83),
            [(WIDTH // 2 - 43, horizon), (WIDTH // 2 + 43, horizon),
             (WIDTH // 2 + 365, HEIGHT), (WIDTH // 2 - 365, HEIGHT)])
        pygame.draw.polygon(self.screen, (91, 91, 96),
            [(WIDTH // 2 - 39, horizon), (WIDTH // 2 + 39, horizon),
             (WIDTH // 2 + 340, HEIGHT), (WIDTH // 2 - 340, HEIGHT)])

        # Perspective lane boundaries.
        for offset in (-1.0, -0.333, 0.333, 1.0):
            tx = WIDTH / 2 + offset * 42
            bx = WIDTH / 2 + offset * 365
            pygame.draw.line(self.screen, (95, 111, 119), (int(tx), horizon), (int(bx), HEIGHT), 2)
            pygame.draw.line(self.screen, (35, 44, 51), (int(tx + 2), horizon), (int(bx + 2), HEIGHT), 1)

        # Six polished rails with dark sides and specular highlights.
        for lane_center in (-0.66, 0, 0.66):
            for rail_offset in (-0.16, 0.16):
                tx = WIDTH / 2 + (lane_center + rail_offset) * 42
                bx = WIDTH / 2 + (lane_center + rail_offset) * 365
                self._draw_rail(tx, bx, horizon)

        # Sleepers use perspective spacing and a subtle alternating material.
        offset = (game.distance * 1.25) % 8
        z = offset
        sleeper_index = 0
        while z < MAX_Z:
            depth = 1.0 - z / MAX_Z
            curve = depth ** 1.55
            y = horizon + curve * 500
            half = 40 + curve * 330
            thickness = max(1, int(1 + curve * 8))
            color = (100, 105, 111) if sleeper_index % 2 else (124, 126, 130)
            pygame.draw.line(self.screen, (22, 30, 36),
                (int(WIDTH / 2 - half), int(y + thickness)),
                (int(WIDTH / 2 + half), int(y + thickness)), thickness + 2)
            pygame.draw.line(self.screen, color,
                (int(WIDTH / 2 - half), int(y)),
                (int(WIDTH / 2 + half), int(y)), thickness)
            z += 8
            sleeper_index += 1

        # Trackside scenery: fence posts, shrubs, stones and tufts of grass.
        # Positions are deterministic and move with game.distance to avoid flicker.
        scenery_rng = random.Random(731)
        for z in range(7, 101, 4):
            _, sy, sc, curve = self.project(0, z)
            if sy < horizon + 4:
                continue
            spread = 48 + curve * 390
            for side_sign in (-1, 1):
                # Small gravel clusters on the dirt shoulder.
                for band in (0.18, 0.31, 0.43):
                    px = WIDTH / 2 + side_sign * (spread + band * 145)
                    stone_r = max(1, int((1.2 + band * 2.0) * sc))
                    stone_y = int(sy + (band * 15 * sc))
                    stone_color = scenery_rng.choice([(119, 119, 111), (137, 130, 116),
                                                       (76, 83, 77), (154, 145, 127)])
                    pygame.draw.ellipse(self.screen, stone_color,
                        (int(px - stone_r * 1.6), stone_y - stone_r,
                         max(2, stone_r * 3), max(2, stone_r * 2)))
                # Low bushes and grass tufts beside the track.
                bush_x = WIDTH / 2 + side_sign * (spread + 92 * sc)
                bush_y = int(sy - 2 * sc)
                bush_w = max(3, int(15 * sc))
                bush_h = max(2, int(8 * sc))
                pygame.draw.ellipse(self.screen, (30, 75, 48),
                    (int(bush_x - bush_w / 2), bush_y - bush_h // 2,
                     bush_w, bush_h))
                pygame.draw.ellipse(self.screen, (53, 112, 65),
                    (int(bush_x - bush_w * .25), bush_y - bush_h,
                     max(2, int(bush_w * .7)), bush_h))
                grass_x = int(WIDTH / 2 + side_sign * (spread + 48 * sc))
                grass_y = int(sy + 1 * sc)
                grass_h = max(2, int(8 * sc))
                pygame.draw.line(self.screen, (95, 139, 75),
                    (grass_x, grass_y), (grass_x - side_sign * int(2 * sc), grass_y - grass_h),
                    max(1, int(sc)))
                pygame.draw.line(self.screen, (117, 151, 81),
                    (grass_x + side_sign * int(2 * sc), grass_y),
                    (grass_x + side_sign * int(4 * sc), grass_y - grass_h),
                    max(1, int(sc)))

        # A low safety fence follows both shoulders in perspective.
        for z in range(12, 101, 10):
            _, fy, fsc, curve = self.project(0, z)
            if fy < horizon + 8:
                continue
            spread = 48 + curve * 390
            post_h = max(3, int(27 * fsc))
            for side_sign in (-1, 1):
                fx = int(WIDTH / 2 + side_sign * (spread + 118 * fsc))
                pygame.draw.line(self.screen, (39, 54, 53),
                    (fx + 2, int(fy)), (fx + 2, int(fy - post_h)), max(1, int(3 * fsc)))
                pygame.draw.line(self.screen, (128, 139, 125),
                    (fx, int(fy)), (fx, int(fy - post_h)), max(1, int(2 * fsc)))
        # Receding trackside lamps and gantry supports create scale cues.
        for z in range(9, 101, 12):
            _, y, scale, curve = self.project(0, z)
            if y < horizon + 5:
                continue
            spread = 48 + curve * 390
            left_x, right_x = WIDTH / 2 - spread, WIDTH / 2 + spread
            pole_h = 94 * scale
            pole_w = max(2, int(4 * scale))
            pole_color = (52, 69, 82)
            for px in (left_x, right_x):
                pygame.draw.rect(self.screen, (18, 29, 39),
                    (int(px + 2), int(y - pole_h), pole_w + 2, int(pole_h)))
                pygame.draw.rect(self.screen, pole_color,
                    (int(px), int(y - pole_h), pole_w, int(pole_h)))
                lamp_r = max(2, int(5 * scale))
                pygame.draw.circle(self.screen, (92, 206, 225),
                    (int(px + pole_w / 2), int(y - pole_h)), lamp_r)

        # Soft vignette keeps attention on the play lane.
        vignette = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
        pygame.draw.rect(vignette, (2, 8, 18, 48), (0, 0, WIDTH, HEIGHT), 22)
        self.screen.blit(vignette, (0, 0))

    def draw_train(self, lane, z, length=25.0):
        """Draw a long train aligned with the rails, with perspective volume."""
        # z is the near/front end; the rest of the carriage extends toward the horizon.
        near_x, near_y, near_scale, _ = self.project(lane, z)
        far_z = min(MAX_Z + 18, z + length)
        far_x, far_y, far_scale, _ = self.project(lane, far_z)

        # Match the tall, chunky train proportions from the earlier version.
        # The body now rises substantially above the rails instead of looking
        # like a low slab, while its footprint still follows the track in depth.
        near_w = max(12, 56 * near_scale)
        far_w = max(4, 56 * far_scale)
        near_h = max(10, 190 * near_scale)
        far_h = max(3, 190 * far_scale)
        side_offset_near = max(3, 15 * near_scale)
        side_offset_far = max(1, 15 * far_scale)

        # Shadow follows the complete footprint of the train on the track.
        shadow = [
            (int(far_x - far_w), int(far_y + 2 * far_scale)),
            (int(far_x + far_w), int(far_y + 2 * far_scale)),
            (int(near_x + near_w * 1.15), int(near_y + 3 * near_scale)),
            (int(near_x - near_w * 1.15), int(near_y + 3 * near_scale)),
        ]
        pygame.draw.polygon(self.screen, (8, 13, 21), shadow)

        # Main body and its visible side face: the body runs along the rail direction.
        roof = [
            (int(far_x - far_w), int(far_y - far_h)),
            (int(far_x + far_w), int(far_y - far_h)),
            (int(near_x + near_w), int(near_y - near_h)),
            (int(near_x - near_w), int(near_y - near_h)),
        ]
        side = [
            (int(far_x + far_w), int(far_y - far_h)),
            (int(far_x + far_w + side_offset_far), int(far_y)),
            (int(near_x + near_w + side_offset_near), int(near_y)),
            (int(near_x + near_w), int(near_y - near_h)),
        ]
        body = [
            (int(far_x - far_w), int(far_y - far_h)),
            (int(far_x + far_w), int(far_y - far_h)),
            (int(near_x + near_w), int(near_y - near_h)),
            (int(near_x - near_w), int(near_y - near_h)),
        ]
        pygame.draw.polygon(self.screen, (7, 28, 43), side)
        pygame.draw.polygon(self.screen, (17, 91, 119), body)
        pygame.draw.polygon(self.screen, (27, 139, 166), [
            body[0], body[1],
            (int(near_x + near_w), int(near_y - near_h * .12)),
            (int(near_x - near_w), int(near_y - near_h * .12)),
        ])
        pygame.draw.polygon(self.screen, (37, 61, 77), roof)
        pygame.draw.line(self.screen, (132, 204, 211), roof[0], roof[1], max(1, int(2 * far_scale)))
        pygame.draw.line(self.screen, (135, 211, 217), roof[3], roof[2], max(1, int(2 * near_scale)))
        pygame.draw.line(self.screen, (5, 25, 39), side[1], side[2], max(1, int(3 * near_scale)))

        # Roof equipment and repeated passenger windows reinforce the train's length.
        segment_count = max(4, min(9, int(length / 5.0)))
        for index in range(segment_count):
            t = (index + 0.5) / segment_count
            cx = far_x + (near_x - far_x) * t
            cy = far_y + (near_y - far_y) * t
            sc = far_scale + (near_scale - far_scale) * t
            # Repeated windows and occasional door panels make it read as
            # connected subway cars, not a single flat obstacle.
            win_w = max(3, int(17 * sc))
            win_h = max(3, int(38 * sc))
            wx = int(cx - win_w / 2)
            wy = int(cy - 145 * sc)
            pygame.draw.rect(self.screen, (4, 29, 48),
                (wx, wy, win_w, win_h), border_radius=max(1, int(3 * sc)))
            pygame.draw.rect(self.screen, (111, 202, 221),
                (wx + max(1, int(sc)), wy + max(1, int(sc)),
                 max(1, win_w - int(2 * sc)), max(1, win_h - int(2 * sc))),
                max(1, int(sc)), border_radius=max(1, int(sc)))
            if index % 3 == 2:
                door_w = max(3, int(13 * sc))
                door_h = max(5, int(76 * sc))
                pygame.draw.rect(self.screen, (8, 56, 76),
                    (int(cx - door_w / 2), int(cy - 82 * sc), door_w, door_h),
                    max(1, int(sc)), border_radius=max(1, int(2 * sc)))
                pygame.draw.line(self.screen, (105, 179, 194),
                    (int(cx), int(cy - 80 * sc)), (int(cx), int(cy - 8 * sc)),
                    max(1, int(sc)))

        # Near-end cab face, angled slightly to show that it has depth.
        face = [
            (int(near_x - near_w), int(near_y - near_h)),
            (int(near_x + near_w), int(near_y - near_h)),
            (int(near_x + near_w * .92), int(near_y)),
            (int(near_x - near_w * .92), int(near_y)),
        ]
        pygame.draw.polygon(self.screen, (8, 29, 44), face)
        windshield = pygame.Rect(int(near_x - near_w * .66), int(near_y - near_h * .91),
                                 max(3, int(near_w * 1.32)), max(3, int(near_h * .43)))
        pygame.draw.rect(self.screen, (5, 30, 50), windshield,
                         border_radius=max(1, int(4 * near_scale)))
        pygame.draw.line(self.screen, (151, 218, 228),
            windshield.topleft, (windshield.right, windshield.top), max(1, int(2 * near_scale)))

        lamp_y = int(near_y - near_h * .12)
        for sign in (-1, 1):
            lx = int(near_x + sign * near_w * .66)
            pygame.draw.circle(self.screen, (255, 190, 94), (lx, lamp_y), max(2, int(3 * near_scale)))
            pygame.draw.circle(self.screen, (255, 247, 211), (lx, lamp_y), max(1, int(1.5 * near_scale)))
        pygame.draw.line(self.screen, (183, 199, 205),
            (int(near_x - near_w), int(near_y - near_h * .025)),
            (int(near_x + near_w), int(near_y - near_h * .025)), max(1, int(3 * near_scale)))

    def draw_hurdle(self, lane, z):
        x, y, scale, _ = self.project(lane, z)
        width, height = max(4, int(94 * scale)), max(4, int(49 * scale))
        rect = pygame.Rect(int(x - width / 2), int(y - height), width, height)
        pygame.draw.ellipse(self.screen, (12, 17, 22),
            (int(x - width * .58), int(y - 4 * scale), int(width * 1.16), max(3, int(10 * scale))))
        # Feet and angled metal braces.
        leg_w = max(2, int(7 * scale))
        for side in (-1, 1):
            lx = int(x + side * width * .38)
            pygame.draw.polygon(self.screen, (74, 83, 91), [
                (lx - leg_w, y - height // 2), (lx + leg_w, y - height // 2),
                (lx + int(leg_w * 1.5), y), (lx - int(leg_w * 1.5), y)])
        pygame.draw.rect(self.screen, (132, 54, 35), rect, border_radius=max(2, int(6 * scale)))
        stripe_h = max(2, int(11 * scale))
        pygame.draw.rect(self.screen, (255, 177, 67),
            (rect.x, rect.y, rect.width, stripe_h), border_radius=max(1, int(3 * scale)))
        for sx in range(rect.x + int(8 * scale), rect.right, max(8, int(23 * scale))):
            pygame.draw.line(self.screen, (255, 224, 153),
                (sx, rect.y + 1), (min(rect.right, sx + int(8 * scale)), rect.y + stripe_h - 1), max(1, int(2 * scale)))
        pygame.draw.rect(self.screen, (61, 38, 34), rect, max(1, int(2 * scale)), border_radius=max(2, int(6 * scale)))

    def draw_overhead(self, lane, z):
        x, y, scale, _ = self.project(lane, z)
        width = max(5, int(112 * scale))
        post_h = max(5, int(112 * scale))
        bar_h = max(3, int(20 * scale))
        top_y = int(y - post_h)
        post_w = max(2, int(10 * scale))
        # Dark cast shadow and supports.
        pygame.draw.ellipse(self.screen, (10, 16, 22),
            (int(x - width * .58), int(y - 3 * scale), int(width * 1.16), max(3, int(10 * scale))))
        for px in (int(x - width / 2), int(x + width / 2 - post_w)):
            pygame.draw.rect(self.screen, (85, 42, 43),
                (px + max(1, int(3 * scale)), top_y, post_w, post_h))
            pygame.draw.rect(self.screen, (176, 63, 56),
                (px, top_y, post_w, post_h))
            pygame.draw.line(self.screen, (244, 139, 103), (px + 1, top_y),
                (px + 1, top_y + post_h), max(1, int(2 * scale)))
        bar = pygame.Rect(int(x - width / 2), top_y, width, bar_h)
        pygame.draw.rect(self.screen, (112, 39, 43), bar.inflate(0, max(2, int(4 * scale))), border_radius=max(2, int(4 * scale)))
        pygame.draw.rect(self.screen, (226, 76, 62), bar, border_radius=max(2, int(4 * scale)))
        pygame.draw.line(self.screen, (255, 190, 113), (bar.left + 3, bar.top + 2),
            (bar.right - 3, bar.top + 2), max(1, int(2 * scale)))
        # Alternating warning blocks.
        block = max(3, int(12 * scale))
        for bx in range(bar.left + block, bar.right - block, block * 2):
            pygame.draw.line(self.screen, (255, 214, 137), (bx, bar.top + 2),
                (min(bar.right, bx + block), bar.bottom - 2), max(1, int(2 * scale)))

    def draw_coin(self, lane, z):
        x, y, scale, _ = self.project(lane, z)
        radius = max(2, int(13 * scale))
        center = (int(x), int(y - 39 * scale))
        # Animated coin rotation and halo, purely visual.
        phase = time.monotonic() * 5.0 + z * 0.12
        squash = max(0.22, abs(math.cos(phase)))
        rw = max(2, int(radius * squash))
        halo = pygame.Surface((radius * 5 + 4, radius * 5 + 4), pygame.SRCALPHA)
        pygame.draw.circle(halo, (255, 196, 54, 28), halo.get_rect().center, radius * 2)
        self.screen.blit(halo, (center[0] - halo.get_width() // 2, center[1] - halo.get_height() // 2))
        pygame.draw.ellipse(self.screen, (115, 66, 12),
            (center[0] - rw - 2, center[1] - radius - 2, (rw + 2) * 2, (radius + 2) * 2))
        pygame.draw.ellipse(self.screen, (255, 181, 35),
            (center[0] - rw, center[1] - radius, rw * 2, radius * 2))
        pygame.draw.ellipse(self.screen, (255, 226, 111),
            (center[0] - max(1, rw - 2), center[1] - radius + 3,
             max(2, (rw - 2) * 2), max(3, (radius - 3) * 2)), max(1, int(2 * scale)))
        if rw > 3:
            self.text("$", center[0], center[1], (130, 81, 15),
                      self.coin_font, center=True)

    def _draw_avatar(self, x, ground_y, scale, character, phase=0.0,
                     jumping=0.0, sliding=False, rolling=False, roll_phase=0.0):
        """Draw a clean runner; rolling is a continuous forward somersault."""
        if rolling:
            # A compact, side-profile human "wheel" that actually tumbles forward.
            # The pose is built as a rounded 3-D volume first, then rotated around
            # its center. The side profile makes this a forward somersault rather
            # than a flat, front-facing sprite spinning like a card.
            duration = 0.78
            progress = (roll_phase % duration) / duration
            pitch = progress * math.tau

            sprite = pygame.Surface((112, 112), pygame.SRCALPHA)
            skin = (238, 185, 145)
            hair = (24, 22, 27) if character == "boy" else (75, 43, 48)
            outfit = (30, 133, 211) if character == "boy" else (239, 67, 143)
            outfit_light = (112, 220, 250) if character == "boy" else (255, 164, 205)
            pants = (35, 51, 82) if character == "boy" else (63, 66, 112)
            shoe = (28, 32, 42)
            outline = (10, 17, 29)

            # Rounded, curled silhouette: head tucked toward the knees.
            # Torso stays narrow; the round outline comes from the tucked pose,
            # not from making the character's body fat.
            pygame.draw.ellipse(sprite, outline, (20, 17, 72, 78))
            pygame.draw.ellipse(sprite, (30, 43, 64), (23, 20, 66, 72))
            pygame.draw.ellipse(sprite, outfit, (27, 24, 58, 64))
            pygame.draw.arc(sprite, outfit_light, (30, 25, 52, 59),
                            math.radians(205), math.radians(330), 4)
            pygame.draw.arc(sprite, (12, 72, 132) if character == "boy"
                            else (151, 34, 91), (30, 27, 52, 58),
                            math.radians(20), math.radians(155), 4)

            # Head at the leading/top edge, chin tucked inward.
            pygame.draw.ellipse(sprite, outline, (22, 12, 31, 31))
            pygame.draw.ellipse(sprite, skin, (25, 15, 25, 25))
            pygame.draw.arc(sprite, hair, (22, 10, 31, 20),
                            math.pi, math.tau, 7)
            if character == "girl":
                pygame.draw.ellipse(sprite, hair, (21, 20, 8, 24))
                pygame.draw.ellipse(sprite, hair, (43, 20, 8, 24))
            pygame.draw.ellipse(sprite, (255, 215, 184), (28, 18, 8, 10))
            pygame.draw.ellipse(sprite, (185, 119, 96), (42, 23, 6, 13))

            # Folded legs make the lower/front half of the wheel.
            # Knees are close to the face, shins fold back toward the torso.
            pygame.draw.line(sprite, outline, (58, 66), (78, 47), 17)
            pygame.draw.line(sprite, pants, (58, 66), (78, 47), 12)
            pygame.draw.ellipse(sprite, (93, 119, 160), (69, 43, 12, 6))
            pygame.draw.line(sprite, outline, (78, 47), (62, 31), 13)
            pygame.draw.line(sprite, pants, (78, 47), (62, 31), 9)
            pygame.draw.line(sprite, outline, (54, 68), (37, 51), 15)
            pygame.draw.line(sprite, pants, (54, 68), (37, 51), 10)
            pygame.draw.line(sprite, outline, (37, 51), (49, 34), 12)
            pygame.draw.line(sprite, pants, (37, 51), (49, 34), 8)
            pygame.draw.ellipse(sprite, shoe, (54, 25, 17, 10))
            pygame.draw.ellipse(sprite, shoe, (43, 28, 15, 9))

            # Arms hug the shins, reinforcing the tight curled-up wheel shape.
            pygame.draw.line(sprite, outline, (39, 43), (30, 58), 9)
            pygame.draw.line(sprite, outfit, (39, 43), (30, 58), 6)
            pygame.draw.line(sprite, outline, (30, 58), (48, 69), 8)
            pygame.draw.line(sprite, outfit, (30, 58), (48, 69), 5)
            pygame.draw.line(sprite, outline, (53, 42), (70, 55), 9)
            pygame.draw.line(sprite, outfit, (53, 42), (70, 55), 6)
            pygame.draw.line(sprite, outline, (70, 55), (57, 70), 8)
            pygame.draw.line(sprite, outfit, (70, 55), (57, 70), 5)
            pygame.draw.circle(sprite, skin, (48, 69), 4)
            pygame.draw.circle(sprite, skin, (57, 70), 4)

            # Cylindrical depth cues: shaded sidewall, rounded end caps and
            # curved highlights/ribs. These rotate with the body, so it reads
            # as a volume instead of a flat cutout.
            pygame.draw.ellipse(sprite, (8, 15, 27, 110), (18, 35, 18, 43))
            pygame.draw.ellipse(sprite, (255, 255, 255, 42), (29, 27, 12, 42))
            pygame.draw.arc(sprite, (170, 222, 255), (27, 23, 57, 63),
                            math.radians(205), math.radians(285), 3)
            pygame.draw.arc(sprite, (8, 36, 68), (25, 26, 61, 61),
                            math.radians(20), math.radians(105), 4)

            # Align the curled body vertically: head above the knees.
            # A forward somersault is rotation around the character's lateral
            # axis, NOT a spin around the screen's vertical axis. Therefore
            # the head must never orbit to the left or right.
            base_size = max(2, int(88 * scale))
            rolling_frame = pygame.transform.smoothscale(sprite, (base_size, base_size))
            rolling_frame = pygame.transform.rotate(rolling_frame, 33.0)

            # Simulate the front-to-back pitch in projection: the body narrows
            # vertically at the edge-on moments, then reappears upside down.
            # Horizontal position is fixed throughout the whole somersault.
            pitch_cos = math.cos(pitch)
            vertical_factor = max(0.10, abs(pitch_cos))
            frame_w, frame_h = rolling_frame.get_size()
            projected_h = max(2, int(frame_h * vertical_factor))
            rolling_frame = pygame.transform.smoothscale(
                rolling_frame, (frame_w, projected_h)
            )
            if pitch_cos < 0:
                rolling_frame = pygame.transform.flip(rolling_frame, False, True)

            bob = (1.0 - abs(pitch_cos)) * 5.0 * scale
            rect = rolling_frame.get_rect(
                center=(int(x), int(ground_y - 48 * scale - bob))
            )
            self.screen.blit(rolling_frame, rect)

            shadow_w = max(12, int(35 * scale * 2))
            pygame.draw.ellipse(
                self.screen, (16, 20, 25),
                (int(x - shadow_w / 2), int(ground_y - 3 * scale),
                 shadow_w, max(3, int(8 * scale)))
            )
            return
        x = int(x)
        ground_y = int(ground_y)
        skin = (238, 185, 145)
        skin_shadow = (205, 143, 111)
        hair = (24, 22, 27) if character == "boy" else (75, 43, 48)
        shoe = (28, 32, 42)

        if character == "girl":
            outfit = (239, 67, 143)
            outfit_light = (255, 164, 205)
            pants = (63, 66, 112)
        else:
            outfit = (30, 133, 211)
            outfit_light = (112, 220, 250)
            pants = (35, 51, 82)

        def pt(px, py):
            return (int(x + px * scale), int(ground_y + py * scale))

        if sliding:
            # Legacy fallback: render a compact roll-like tuck if called directly.
            pygame.draw.ellipse(
                self.screen, (18, 22, 28),
                (int(x - 43 * scale), int(ground_y - 9 * scale),
                 int(88 * scale), int(17 * scale))
            )
            pygame.draw.line(self.screen, pants, pt(-28, -13), pt(10, -12),
                             max(5, int(16 * scale)))
            pygame.draw.line(self.screen, outfit, pt(-15, -20), pt(22, -24),
                             max(7, int(22 * scale)))
            pygame.draw.circle(self.screen, skin, pt(31, -27), max(5, int(14 * scale)))
            pygame.draw.ellipse(
                self.screen, hair,
                (int(x + 18 * scale), int(ground_y - 43 * scale),
                 max(5, int(29 * scale)), max(5, int(13 * scale)))
            )
            if character == "boy":
                pygame.draw.circle(self.screen, shoe, pt(39, -28), max(2, int(2.4 * scale)))
                pygame.draw.circle(self.screen, shoe, pt(47, -28), max(2, int(2.4 * scale)))
            return

        bob = math.sin(phase * 2.0) * 2.2 * scale
        jump_lift = jumping * scale
        gy = ground_y - jump_lift
        # Ground shadow remains on the track while the character jumps.
        shadow_w = max(12, int((31 - min(jumping * 0.07, 15)) * scale * 2))
        pygame.draw.ellipse(
            self.screen, (18, 22, 28),
            (x - shadow_w // 2, ground_y - int(3 * scale),
             shadow_w, max(3, int(8 * scale)))
        )

        stride = math.sin(phase) * 13 * scale
        arm = math.sin(phase + math.pi) * 10 * scale
        hip = (x, int(gy - 34 * scale + bob))
        left_foot = (int(x - 10 * scale + stride), int(gy - 2 * scale))
        right_foot = (int(x + 10 * scale - stride), int(gy - 2 * scale))

        # Legs and shoes
        pygame.draw.line(self.screen, pants, hip, left_foot, max(5, int(11 * scale)))
        pygame.draw.line(self.screen, pants, hip, right_foot, max(5, int(11 * scale)))
        pygame.draw.ellipse(
            self.screen, shoe,
            (left_foot[0] - int(7 * scale), left_foot[1] - int(3 * scale),
             max(8, int(17 * scale)), max(5, int(8 * scale)))
        )
        pygame.draw.ellipse(
            self.screen, shoe,
            (right_foot[0] - int(7 * scale), right_foot[1] - int(3 * scale),
             max(8, int(17 * scale)), max(5, int(8 * scale)))
        )

        # Torso, neck and arms
        torso = pygame.Rect(
            int(x - 14 * scale), int(gy - 79 * scale + bob),
            max(12, int(28 * scale)), max(20, int(47 * scale))
        )
        pygame.draw.rect(self.screen, (13, 23, 34), torso.inflate(max(2, int(4 * scale)), max(2, int(4 * scale))),
                         border_radius=max(4, int(10 * scale)))
        pygame.draw.rect(self.screen, outfit, torso,
                         border_radius=max(4, int(9 * scale)))
        pygame.draw.line(
            self.screen, outfit_light,
            pt(-5, -72), pt(-5, -47), max(2, int(4 * scale))
        )
        shoulder_y = gy - 70 * scale + bob
        pygame.draw.line(
            self.screen, outfit, (x - int(11 * scale), int(shoulder_y)),
            (int(x - 26 * scale - arm), int(gy - 44 * scale)),
            max(4, int(8 * scale))
        )
        pygame.draw.line(
            self.screen, outfit, (x + int(11 * scale), int(shoulder_y)),
            (int(x + 26 * scale + arm), int(gy - 44 * scale)),
            max(4, int(8 * scale))
        )
        pygame.draw.circle(self.screen, skin, pt(-26 - arm / scale, -43),
                           max(3, int(5 * scale)))
        pygame.draw.circle(self.screen, skin, pt(26 + arm / scale, -43),
                           max(3, int(5 * scale)))

        # Head and hair
        head_center = (x, int(gy - 98 * scale + bob))
        head_r = max(7, int(16 * scale))
        pygame.draw.circle(self.screen, (12, 20, 30), head_center, head_r + max(1, int(2 * scale)))
        pygame.draw.circle(self.screen, skin, head_center, head_r)
        pygame.draw.circle(self.screen, (255, 218, 188),
                           (head_center[0] - int(4 * scale), head_center[1] - int(5 * scale)),
                           max(2, int(3 * scale)))
        # A solid upper hair cap (no curved stroke around the jaw/chin).
        pygame.draw.ellipse(
            self.screen, hair,
            (head_center[0] - head_r, head_center[1] - head_r - int(2 * scale),
             head_r * 2, max(6, int(13 * scale)))
        )

        # Face features are deliberately drawn at the same scale as the head,
        # so they remain readable both in the menu portraits and during play.
        eye_y = head_center[1] + int(1 * scale)
        eye_dx = max(2, int(6 * scale))
        eye_r = max(1, int(2.4 * scale))
        for side_sign in (-1, 1):
            ex = x + side_sign * eye_dx
            brow_y = eye_y - int(5 * scale)
            pygame.draw.line(self.screen, (78, 43, 39),
                (ex - int(2.5 * scale), brow_y), (ex + int(2.5 * scale), brow_y - int(1 * scale)),
                max(1, int(1.5 * scale)))
            pygame.draw.circle(self.screen, (255, 250, 239), (ex, eye_y), max(2, eye_r + 1))
            pygame.draw.circle(self.screen, (44, 38, 42), (ex, eye_y), eye_r)
            pygame.draw.circle(self.screen, (255, 255, 255),
                (ex - max(1, int(scale)), eye_y - max(1, int(scale))), max(1, int(scale)))

        # Tiny nose, warm cheeks and a friendly smile add personality.
        pygame.draw.circle(self.screen, (220, 145, 121),
            (x, head_center[1] + int(6 * scale)), max(1, int(1.7 * scale)))
        cheek_y = head_center[1] + int(7 * scale)
        for side_sign in (-1, 1):
            pygame.draw.ellipse(self.screen, (238, 133, 129),
                (x + side_sign * int(8 * scale) - int(2 * scale), cheek_y,
                 max(2, int(4 * scale)), max(2, int(2 * scale))))
        smile_rect = pygame.Rect(x - int(4 * scale), head_center[1] + int(7 * scale),
                                 max(3, int(8 * scale)), max(3, int(5 * scale)))
        pygame.draw.arc(self.screen, (130, 65, 62), smile_rect,
                        math.pi + 0.15, math.tau - 0.15, max(1, int(scale)))

        if character == "girl":
            # Long hair, side fringe, a bright hair clip and soft lashes.
            # Long hair stays behind the cheeks and jaw; the face remains clean-shaven.
            for side_sign in (-1, 1):
                lock = pygame.Rect(
                    head_center[0] + side_sign * int(10 * scale) - int(4 * scale),
                    head_center[1] - int(1 * scale),
                    max(5, int(9 * scale)), max(12, int(30 * scale)))
                pygame.draw.ellipse(self.screen, hair, lock)
            pygame.draw.polygon(self.screen, hair, [
                (head_center[0] - head_r, head_center[1] - int(3 * scale)),
                (head_center[0] - int(8 * scale), head_center[1] - head_r - int(2 * scale)),
                (head_center[0] + int(4 * scale), head_center[1] - head_r),
                (head_center[0] + int(12 * scale), head_center[1] - int(4 * scale)),
                (head_center[0] + int(2 * scale), head_center[1] + int(1 * scale)),
                (head_center[0] - int(5 * scale), head_center[1] - int(2 * scale)),
            ])
            pygame.draw.line(self.screen, (30, 24, 34),
                (x - eye_dx - int(3 * scale), eye_y - int(1 * scale)),
                (x - eye_dx - int(5 * scale), eye_y - int(3 * scale)), max(1, int(scale)))
            pygame.draw.line(self.screen, (30, 24, 34),
                (x + eye_dx + int(3 * scale), eye_y - int(1 * scale)),
                (x + eye_dx + int(5 * scale), eye_y - int(3 * scale)), max(1, int(scale)))
            clip = (head_center[0] + int(10 * scale), head_center[1] - int(10 * scale))
            pygame.draw.circle(self.screen, (255, 111, 177), clip, max(2, int(3 * scale)))
            pygame.draw.circle(self.screen, (255, 218, 231), clip, max(1, int(scale)))
        else:
            # Distinctive round glasses with a blue glint.
            lens_r = max(2, int(5.2 * scale))
            pygame.draw.circle(self.screen, (22, 31, 45), (x - eye_dx, eye_y), lens_r,
                               max(1, int(1.5 * scale)))
            pygame.draw.circle(self.screen, (22, 31, 45), (x + eye_dx, eye_y), lens_r,
                               max(1, int(1.5 * scale)))
            pygame.draw.line(self.screen, (22, 31, 45),
                (x - int(1 * scale), eye_y), (x + int(1 * scale), eye_y), max(1, int(1.5 * scale)))
            pygame.draw.line(self.screen, (113, 207, 239),
                (x - eye_dx - int(2 * scale), eye_y - int(2 * scale)),
                (x - eye_dx, eye_y - int(3 * scale)), max(1, int(scale)))

    def draw_player(self, game):
        x = WIDTH / 2 + game.player_x * 205
        ground_y = HEIGHT - 88
        phase = time.monotonic() * (10.5 + game.speed * 0.20)
        roll_phase = 0.0
        if game.roll_started_at is not None:
            roll_phase = time.monotonic() - game.roll_started_at
        self._draw_avatar(
            x, ground_y, 1.0, game.selected_character or "boy",
            phase=phase, jumping=game.jump_y,
            rolling=game.sliding_time > 0,
            roll_phase=roll_phase
        )

    def _rounded_panel(self, rect, fill, border=None, radius=18, width=2):
        shadow = rect.move(0, 7)
        pygame.draw.rect(self.screen, (3, 8, 16), shadow, border_radius=radius)
        pygame.draw.rect(self.screen, fill, rect, border_radius=radius)
        if border:
            pygame.draw.rect(self.screen, border, rect, width, border_radius=radius)

    def draw_selection_screen(self, game, controller_state):
        self.draw_background(game)
        shade = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
        shade.fill((3, 8, 20, 142))
        self.screen.blit(shade, (0, 0))

        # Header with restrained glow and hierarchy.
        self.text("TRACK RUNNER", WIDTH / 2 + 2, 86 + 3, (3, 10, 22), self.huge_font, center=True)
        self.text("TRACK RUNNER", WIDTH / 2, 86, (99, 231, 242), self.huge_font, center=True)
        pygame.draw.line(self.screen, (76, 199, 218), (405, 137), (695, 137), 2)
        self.text("CHOOSE YOUR RUNNER", WIDTH / 2, 166, WHITE, self.title_font, center=True)
        self.text("Pick a character and get ready to run", WIDTH / 2, 201,
                  (184, 203, 218), self.small_font, center=True)

        cards = [
            (pygame.Rect(190, 248, 320, 340), "boy", "BOY",
             "ROUND GLASSES  •  BLUE KIT", (62, 177, 231)),
            (pygame.Rect(590, 248, 320, 340), "girl", "GIRL",
             "PINK KIT  •  LONG HAIR", (244, 112, 174)),
        ]
        mouse_pos = pygame.mouse.get_pos()
        for rect, key, label, subtitle, accent in cards:
            hovered = rect.collidepoint(mouse_pos)
            edge = (236, 250, 255) if hovered else accent
            card_fill = (13, 27, 45) if not hovered else (19, 40, 61)
            self._rounded_panel(rect, card_fill, edge, 24, 3 if hovered else 2)
            # Accent header strip and character spotlight.
            strip = pygame.Rect(rect.x + 2, rect.y + 2, rect.width - 4, 6)
            pygame.draw.rect(self.screen, accent, strip, border_radius=5)
            pygame.draw.ellipse(self.screen, (*accent, 32),
                (rect.centerx - 105, rect.y + 78, 210, 180))
            self.text(label, rect.centerx, rect.y + 42, accent, self.title_font, center=True)
            self._draw_avatar(rect.centerx, rect.y + 266, 1.72, key,
                              phase=time.monotonic() * 2.5)
            self.text(subtitle, rect.centerx, rect.y + 300,
                      (219, 231, 241), self.label_font, center=True)
            btn = pygame.Rect(rect.x + 65, rect.bottom - 34, rect.width - 130, 25)
            pygame.draw.rect(self.screen, accent if hovered else (30, 52, 72), btn, border_radius=12)
            self.text("CLICK TO SELECT", btn.centerx, btn.centery,
                      (8, 18, 29) if hovered else WHITE, self.label_font, center=True)

        status = controller_state["status"]
        status_color = (91, 229, 164) if status == "TRACKING" else (255, 199, 104)
        status_panel = pygame.Rect(300, 615, 500, 35)
        self._rounded_panel(status_panel, (9, 19, 32), (47, 80, 102), 14, 1)
        pygame.draw.circle(self.screen, status_color, (status_panel.x + 20, status_panel.centery), 5)
        self.text(f"WEBCAM  /  {status[:30]}", status_panel.x + 36,
                  status_panel.centery, status_color, self.label_font)
        self.text("1 / 2  TO SELECT     •     ESC  TO QUIT", WIDTH / 2, 673,
                  (173, 194, 210), self.label_font, center=True)

    def draw_hud(self, game, controller_state):
        # Layered glass-like HUD; all values are read-only presentation.
        top = pygame.Surface((WIDTH, 88), pygame.SRCALPHA)
        top.fill((5, 12, 24, 218))
        self.screen.blit(top, (0, 0))
        pygame.draw.line(self.screen, (60, 186, 207), (0, 86), (WIDTH, 86), 2)

        self.text("TRACK", 22, 11, (104, 226, 239), self.title_font)
        self.text("RUNNER", 22, 42, (205, 222, 235), self.label_font)

        metrics = [
            (300, "SCORE", f"{game.score:07d}", (235, 244, 250)),
            (500, "COINS", f"{game.coins:03d}", (255, 206, 76)),
            (690, "SPEED", f"{game.speed:04.1f}", (111, 222, 239)),
        ]
        for x, label, value, color in metrics:
            self.text(label, x, 12, (139, 162, 181), self.label_font)
            self.text(value, x, 34, color, self.title_font)

        lane_names = {-1: "LEFT", 0: "CENTER", 1: "RIGHT"}
        lane_box = pygame.Rect(910, 18, 165, 49)
        pygame.draw.rect(self.screen, (16, 35, 49), lane_box, border_radius=12)
        pygame.draw.rect(self.screen, (59, 115, 132), lane_box, 1, border_radius=12)
        self.text("LANE", lane_box.x + 12, lane_box.y + 7, (136, 166, 184), self.label_font)
        self.text(lane_names[game.lane], lane_box.centerx + 25, lane_box.y + 27,
                  (106, 231, 170), self.small_font, center=True)

        # Webcam preview remains visible with its four gesture guide lines.
        frame = controller_state["frame"]
        preview_rect = pygame.Rect(18, 535, 192, 144)
        if frame is not None:
            preview = cv2.resize(frame, (192, 144), interpolation=cv2.INTER_AREA)
            preview = cv2.cvtColor(preview, cv2.COLOR_BGR2RGB)
            preview_surface = pygame.surfarray.make_surface(preview.swapaxes(0, 1))
            self.screen.blit(preview_surface, preview_rect.topleft)
        else:
            pygame.draw.rect(self.screen, (12, 24, 37), preview_rect)
            self.text("CAMERA", preview_rect.centerx, preview_rect.centery,
                      (125, 158, 177), self.small_font, center=True)
        pygame.draw.rect(self.screen, (217, 236, 244), preview_rect, 2, border_radius=7)

        status = controller_state["status"]
        status_color = (92, 229, 164) if status == "TRACKING" else (255, 197, 104)
        self.text(status[:27], 226, 548, status_color, self.small_font)
        self.text(controller_state["action"], 226, 574, (226, 237, 245), self.small_font)
        pygame.draw.line(self.screen, (66, 91, 108), (226, 601), (430, 601), 1)
        self.text("A / D  •  CHANGE LANE", 226, 612, (178, 200, 215), self.label_font)
        self.text("W  JUMP     S  ROLL", 226, 637, (178, 200, 215), self.label_font)

    def draw(self, game, controller_state):
        if not game.started:
            self.draw_selection_screen(game, controller_state)
            return

        self.draw_background(game)

        # Objects farther away are drawn first.
        for obj in sorted(game.objects, key=lambda item: item.z, reverse=True):
            if obj.z > MAX_Z + 20:
                continue

            if obj.kind == "train":
                self.draw_train(obj.lane, obj.z, getattr(obj, "length", 25.0))
            elif obj.kind == "hurdle":
                self.draw_hurdle(obj.lane, obj.z)
            elif obj.kind == "overhead":
                self.draw_overhead(obj.lane, obj.z)
            elif obj.kind == "coin":
                self.draw_coin(obj.lane, obj.z)

        self.draw_player(game)
        # A subtle lower-screen color wash adds a cinematic foreground depth cue.
        grade = pygame.Surface((WIDTH, 110), pygame.SRCALPHA)
        grade.fill((5, 11, 20, 28))
        self.screen.blit(grade, (0, HEIGHT - 110))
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
        overlay.fill((1, 5, 14, 176))
        self.screen.blit(overlay, (0, 0))

        panel = pygame.Rect(175, 235, WIDTH - 350, 220)
        glow = pygame.Surface((panel.width + 70, panel.height + 70), pygame.SRCALPHA)
        pygame.draw.rect(glow, (*color, 24), glow.get_rect(), border_radius=32)
        self.screen.blit(glow, (panel.x - 35, panel.y - 35))
        self._rounded_panel(panel, (8, 19, 34), color, 24, 3)
        pygame.draw.line(self.screen, (*color,), (panel.x + 35, panel.y + 17),
                         (panel.right - 35, panel.y + 17), 2)
        self.text(title, WIDTH / 2 + 2, 306 + 2, (3, 9, 17), self.big_font, center=True)
        self.text(title, WIDTH / 2, 306, color, self.big_font, center=True)
        self.text(subtitle, WIDTH / 2, 376, (225, 237, 245), self.small_font, center=True)
        hint = "PRESS  R  TO RUN AGAIN" if title == "GAME OVER" else "KEEP YOUR HEAD INSIDE THE CAMERA FRAME"
        self.text(hint, WIDTH / 2, 418, (108, 222, 235), self.label_font, center=True)



# ============================================================
# MAIN
# ============================================================

def main():
    pygame.init()
    pygame.display.set_caption("Track Runner - Choose Your Runner")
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
        "lane_target": 0,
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

                if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1 and not game.started:
                    mx, my = event.pos
                    if 190 <= mx <= 510 and 255 <= my <= 585:
                        game.selected_character = "boy"
                        game.started = True
                    elif 590 <= mx <= 910 and 255 <= my <= 585:
                        game.selected_character = "girl"
                        game.started = True

                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        return

                    if not game.started:
                        if event.key == pygame.K_1:
                            game.selected_character = "boy"
                            game.started = True
                        elif event.key == pygame.K_2:
                            game.selected_character = "girl"
                            game.started = True

                    if event.key == pygame.K_r and game.game_over:
                        game.reset()

                    # Keyboard controls are kept for testing without webcam.
                    if game.started and event.key in (pygame.K_LEFT, pygame.K_a):
                        game.change_lane(-1)
                    elif game.started and event.key in (pygame.K_RIGHT, pygame.K_d):
                        game.change_lane(1)
                    elif game.started and event.key in (pygame.K_UP, pygame.K_w, pygame.K_SPACE):
                        game.jump()
                    elif game.started and event.key in (pygame.K_DOWN, pygame.K_s):
                        game.slide()

            last_controller_state = controller.get_state()

            if game.started and last_controller_state["calibrated"] and not game.game_over:
                # The webcam continuously selects the lane from the current
                # nose position; returning the head to center returns the runner
                # to the center lane as well.
                game.set_lane(last_controller_state["lane_target"])

                for _ in range(last_controller_state["jump_count"]):
                    game.jump()

                if last_controller_state["squatting"]:
                    game.slide()

            if game.started and last_controller_state["calibrated"]:
                game.update(dt)

            renderer.draw(game, last_controller_state)
            pygame.display.flip()
            clock.tick(FPS)

    finally:
        controller.stop()
        pygame.quit()


if __name__ == "__main__":
    main()
