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
SLIDE_DURATION = 0.64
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

                                # Nose up = jump; nose down = slide.
                                if vertical_state == "STANDING":
                                    if dy <= -JUMP_OFFSET:
                                        vertical_state = "JUMPING"
                                        jump_event = True
                                    elif dy >= SQUAT_OFFSET:
                                        vertical_state = "SQUATTING"
                                elif vertical_state == "JUMPING":
                                    if dy >= -JUMP_RELEASE_OFFSET:
                                        vertical_state = "STANDING"
                                elif vertical_state == "SQUATTING":
                                    if dy <= SQUAT_RELEASE_OFFSET:
                                        vertical_state = "STANDING"

                                squatting = vertical_state == "SQUATTING"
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
                        left_line = int((baseline_x - LEFT_OFFSET) * w)
                        right_line = int((baseline_x + RIGHT_OFFSET) * w)
                        cv2.line(frame, (left_line, 0), (left_line, h), (255, 0, 255), 1)
                        cv2.line(frame, (right_line, 0), (right_line, h), (255, 0, 255), 1)
                        cv2.line(frame, (0, int(baseline_y * h)),
                                 (w, int(baseline_y * h)), (255, 255, 255), 1)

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

    def slide(self):
        if self.game_over:
            return

        if self.jump_y <= 3:
            self.sliding_time = max(self.sliding_time, SLIDE_DURATION)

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
        """Neon-night environment with layered skyline and illuminated track."""
        # Smooth dusk-to-night gradient.
        for y in range(HEIGHT):
            t = y / HEIGHT
            eased = t * t * (3 - 2 * t)
            top = (10, 17, 38)
            bottom = (35, 54, 72)
            color = tuple(int(top[i] * (1 - eased) + bottom[i] * eased) for i in range(3))
            pygame.draw.line(self.screen, color, (0, y), (WIDTH, y))

        # Atmospheric horizon glow.
        glow = pygame.Surface((WIDTH, 230), pygame.SRCALPHA)
        pygame.draw.ellipse(glow, (38, 170, 190, 28), (170, 95, 760, 150))
        pygame.draw.ellipse(glow, (95, 75, 190, 20), (300, 115, 500, 100))
        self.screen.blit(glow, (0, 60))

        # Small distant stars / city lights (deterministic positions).
        star_rng = random.Random(21)
        for _ in range(65):
            sx = star_rng.randrange(0, WIDTH)
            sy = star_rng.randrange(18, 175)
            r = star_rng.choice((1, 1, 2))
            pygame.draw.circle(self.screen, (115, 166, 190), (sx, sy), r)

        horizon = 190
        pygame.draw.rect(self.screen, (17, 25, 34), (0, horizon, WIDTH, HEIGHT-horizon))

        # Layered city silhouette with glowing windows.
        skyline_rng = random.Random(8)
        x = -10
        while x < WIDTH:
            bw = skyline_rng.randint(38, 82)
            bh = skyline_rng.randint(45, 130)
            building = pygame.Rect(x, horizon - bh, bw, bh)
            shade = skyline_rng.choice([(22, 36, 52), (27, 43, 58), (31, 48, 62)])
            pygame.draw.rect(self.screen, shade, building)
            pygame.draw.line(self.screen, (42, 91, 112), building.topleft,
                             (building.right, building.top), 2)
            for wy in range(building.top + 10, building.bottom - 5, 14):
                for wx in range(building.left + 7, building.right - 5, 13):
                    if skyline_rng.random() < 0.32:
                        wc = skyline_rng.choice([(54, 133, 151), (177, 139, 75), (65, 103, 137)])
                        pygame.draw.rect(self.screen, wc, (wx, wy, 4, 6))
            x += bw + skyline_rng.randint(5, 13)

        # Track bed and subtle side shoulders.
        pygame.draw.polygon(self.screen, (24, 34, 43),
            [(WIDTH//2-48, horizon), (WIDTH//2+48, horizon),
             (WIDTH//2+390, HEIGHT), (WIDTH//2-390, HEIGHT)])
        pygame.draw.polygon(self.screen, (31, 47, 57),
            [(WIDTH//2-42, horizon), (WIDTH//2+42, horizon),
             (WIDTH//2+350, HEIGHT), (WIDTH//2-350, HEIGHT)])

        # Lane boundaries with restrained cyan edge lighting.
        for offset in (-1.0, -0.333, 0.333, 1.0):
            top_x = WIDTH / 2 + offset * 42
            bottom_x = WIDTH / 2 + offset * 365
            color = (42, 117, 137) if abs(offset) == 1 else (69, 83, 94)
            pygame.draw.line(self.screen, color, (int(top_x), horizon),
                             (int(bottom_x), HEIGHT), 2 if abs(offset) == 1 else 1)

        # Six metallic rails, with a bright inner highlight.
        for lane_center in (-0.66, 0, 0.66):
            for rail_offset in (-0.16, 0.16):
                top_x = WIDTH / 2 + (lane_center + rail_offset) * 42
                bottom_x = WIDTH / 2 + (lane_center + rail_offset) * 365
                pygame.draw.line(self.screen, (89, 113, 127),
                    (int(top_x), horizon), (int(bottom_x), HEIGHT), 5)
                pygame.draw.line(self.screen, (174, 197, 205),
                    (int(top_x-1), horizon), (int(bottom_x-1), HEIGHT), 1)

        # Animated sleepers give a stronger sense of forward motion.
        offset = (game.distance * 1.25) % 8
        z = offset
        while z < MAX_Z:
            depth = 1.0 - z / MAX_Z
            curve = depth ** 1.55
            y = horizon + curve * 500
            half = 40 + curve * 330
            thickness = max(1, int(1 + curve * 7))
            pygame.draw.line(self.screen, (57, 75, 87),
                (int(WIDTH/2-half), int(y)), (int(WIDTH/2+half), int(y)), thickness)
            z += 8

        # Side pylons and overhead cables.
        for z in range(8, 101, 12):
            _, y, scale, curve = self.project(0, z)
            if y < horizon + 4:
                continue
            left_x = WIDTH/2 - (48 + curve*390)
            right_x = WIDTH/2 + (48 + curve*390)
            pole_h = 90 * scale
            pole_w = max(2, int(5*scale))
            color = (48, 83, 99)
            for px in (left_x, right_x):
                pygame.draw.rect(self.screen, color,
                    (int(px), int(y-pole_h), pole_w, int(pole_h)))
                pygame.draw.line(self.screen, (77, 156, 169),
                    (int(px), int(y-pole_h)), (int(px), int(y-pole_h)+int(pole_h)), 1)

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
        # Soft halo and metallic coin face.
        halo = pygame.Surface((radius*6+4, radius*6+4), pygame.SRCALPHA)
        pygame.draw.circle(halo, (255, 190, 45, 34),
                           (halo.get_width()//2, halo.get_height()//2), radius*2)
        self.screen.blit(halo, (center[0]-halo.get_width()//2,
                                center[1]-halo.get_height()//2))
        pygame.draw.circle(self.screen, (105, 66, 16), center, radius+3)
        pygame.draw.circle(self.screen, (255, 176, 35), center, radius+1)
        pygame.draw.circle(self.screen, (255, 220, 92), center, radius)
        pygame.draw.circle(self.screen, (255, 246, 190), center,
                           max(1, int(radius*.56)), max(1, int(scale*2)))
        pygame.draw.arc(self.screen, (255, 255, 225),
            (center[0]-radius+2, center[1]-radius+2, max(2, radius*2-4), max(2, radius*2-4)),
            math.pi*1.05, math.pi*1.8, max(1, int(scale*2)))

    def _draw_avatar(self, x, ground_y, scale, character, phase=0.0,
                     jumping=0.0, sliding=False):
        """Draw a clean, readable cartoon runner with character-specific details."""
        x = int(x)
        ground_y = int(ground_y)
        skin = (238, 185, 145)
        skin_shadow = (205, 143, 111)
        hair = (24, 22, 27)
        shoe = (28, 32, 42)

        if character == "girl":
            outfit = (244, 91, 157)
            outfit_light = (255, 160, 197)
            pants = (54, 57, 91)
        else:
            outfit = (44, 112, 184)
            outfit_light = (90, 190, 225)
            pants = (39, 48, 68)

        def pt(px, py):
            return (int(x + px * scale), int(ground_y + py * scale))

        if sliding:
            # Low, forward-leaning slide pose.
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
            pygame.draw.arc(
                self.screen, hair,
                (int(x + 18 * scale), int(ground_y - 43 * scale),
                 int(29 * scale), int(28 * scale)),
                math.pi, math.tau, max(2, int(7 * scale))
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
        pygame.draw.circle(self.screen, skin, head_center, head_r)
        pygame.draw.arc(
            self.screen, hair,
            (head_center[0] - head_r, head_center[1] - head_r - int(3 * scale),
             head_r * 2, head_r * 2),
            math.pi, math.tau, max(3, int(7 * scale))
        )
        pygame.draw.ellipse(
            self.screen, hair,
            (head_center[0] - head_r, head_center[1] - head_r,
             head_r * 2, max(5, int(11 * scale)))
        )

        if character == "girl":
            # Long black hair and a small pink hair tie.
            pygame.draw.ellipse(
                self.screen, hair,
                (head_center[0] + int(8 * scale),
                 head_center[1] - int(2 * scale),
                 max(5, int(10 * scale)), int(27 * scale))
            )
            pygame.draw.circle(
                self.screen, (255, 190, 215),
                (head_center[0] + int(13 * scale),
                 head_center[1] + int(17 * scale)),
                max(2, int(3 * scale))
            )
        else:
            # Round glasses are the boy's signature detail.
            lens_r = max(2, int(5.2 * scale))
            eye_y = head_center[1] + int(1 * scale)
            eye_dx = int(6 * scale)
            pygame.draw.circle(self.screen, (25, 30, 38),
                               (x - eye_dx, eye_y), lens_r, max(1, int(1.5 * scale)))
            pygame.draw.circle(self.screen, (25, 30, 38),
                               (x + eye_dx, eye_y), lens_r, max(1, int(1.5 * scale)))
            pygame.draw.line(self.screen, (25, 30, 38),
                             (x - int(1 * scale), eye_y),
                             (x + int(1 * scale), eye_y), max(1, int(1.5 * scale)))

    def draw_player(self, game):
        x = WIDTH / 2 + game.player_x * 205
        ground_y = HEIGHT - 88
        phase = time.monotonic() * (10.5 + game.speed * 0.20)
        self._draw_avatar(
            x, ground_y, 1.0, game.selected_character or "boy",
            phase=phase, jumping=game.jump_y,
            sliding=game.sliding_time > 0
        )

    def draw_selection_screen(self, game, controller_state):
        self.draw_background(game)
        shade = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
        shade.fill((5, 10, 22, 175))
        self.screen.blit(shade, (0, 0))

        self.text("TRACK RUNNER", WIDTH / 2, 92, CYAN,
                  self.big_font, center=True)
        self.text("CHOOSE YOUR RUNNER", WIDTH / 2, 160, WHITE,
                  self.title_font, center=True)
        self.text("Select a character to start playing", WIDTH / 2, 198,
                  (190, 205, 220), self.small_font, center=True)

        cards = [
            (pygame.Rect(190, 255, 320, 330), "boy", "BOY",
             "Black hair  |  Round glasses", (44, 112, 184)),
            (pygame.Rect(590, 255, 320, 330), "girl", "GIRL",
             "Black hair  |  Pink outfit", (244, 91, 157)),
        ]
        mouse_pos = pygame.mouse.get_pos()
        for rect, key, label, subtitle, accent in cards:
            hovered = rect.collidepoint(mouse_pos)
            border = (255, 255, 255) if hovered else accent
            shadow = rect.move(0, 9)
            pygame.draw.rect(self.screen, (3, 7, 15), shadow, border_radius=24)
            pygame.draw.rect(self.screen, (13, 25, 42), rect, border_radius=22)
            pygame.draw.rect(self.screen, border, rect, 3 if hovered else 2, border_radius=22)
            if hovered:
                pygame.draw.line(self.screen, CYAN, (rect.x+24, rect.y+68),
                                 (rect.right-24, rect.y+68), 2)
            self.text(label, rect.centerx, rect.y + 38, accent,
                      self.title_font, center=True)
            self._draw_avatar(rect.centerx, rect.y + 250, 1.55, key,
                              phase=time.monotonic() * 2.5)
            self.text(subtitle, rect.centerx, rect.y + 285,
                      WHITE, self.small_font, center=True)
            self.text("CLICK TO SELECT", rect.centerx, rect.y + 312,
                      (180, 195, 210), self.small_font, center=True)

        status = controller_state["status"]
        self.text(f"WEBCAM: {status[:30]}", WIDTH / 2, 630,
                  GREEN if status == "TRACKING" else YELLOW,
                  self.small_font, center=True)
        self.text("You can also press 1 for Boy or 2 for Girl",
                  WIDTH / 2, 656, WHITE, self.small_font, center=True)

    def draw_hud(self, game, controller_state):
        # Compact glass-style score bar.
        panel = pygame.Surface((WIDTH, 82), pygame.SRCALPHA)
        panel.fill((5, 11, 24, 205))
        self.screen.blit(panel, (0, 0))
        pygame.draw.line(self.screen, (48, 151, 174), (0, 80), (WIDTH, 80), 2)

        self.text("TRACK", 24, 10, CYAN, self.title_font)
        self.text("RUNNER", 24, 42, (175, 198, 211), self.small_font)

        stats = [
            (300, "SCORE", f"{game.score:06d}", WHITE),
            (500, "COINS", f"{game.coins:03d}", YELLOW),
            (690, "SPEED", f"{game.speed:04.1f}", CYAN),
        ]
        for x, label, value, color in stats:
            pygame.draw.line(self.screen, (51, 72, 89), (x-18, 17), (x-18, 64), 1)
            self.text(label, x, 12, (139, 164, 181), self.small_font)
            self.text(value, x, 35, color, self.font)

        lane_names = {-1: "LEFT", 0: "CENTER", 1: "RIGHT"}
        lane_box = pygame.Rect(900, 17, 170, 48)
        pygame.draw.rect(self.screen, (17, 38, 51), lane_box, border_radius=13)
        pygame.draw.rect(self.screen, (48, 151, 174), lane_box, 1, border_radius=13)
        self.text("LANE", 914, 23, (139, 164, 181), self.small_font)
        self.text(lane_names[game.lane], 974, 22, GREEN, self.font)

        # Webcam monitor card.
        card = pygame.Rect(14, 520, 214, 169)
        pygame.draw.rect(self.screen, (7, 15, 27), card, border_radius=13)
        pygame.draw.rect(self.screen, (55, 142, 160), card, 2, border_radius=13)
        frame = controller_state["frame"]
        if frame is not None:
            preview = cv2.resize(frame, (198, 144))
            preview = cv2.cvtColor(preview, cv2.COLOR_BGR2RGB)
            preview_surface = pygame.surfarray.make_surface(preview.swapaxes(0, 1))
            self.screen.blit(preview_surface, (22, 538))
        else:
            self.text("CAMERA", card.centerx, 595, (126, 151, 166), self.small_font, center=True)
        pygame.draw.rect(self.screen, (155, 190, 200), (22, 538, 198, 144), 1, border_radius=7)
        status = controller_state["status"]
        status_color = GREEN if status == "TRACKING" else YELLOW
        self.text(status[:27], 248, 548, status_color, self.small_font)
        self.text(controller_state["action"], 248, 576, WHITE, self.font)
        self.text("MOVE   A / D     or     ← / →", 248, 617, (188, 207, 218), self.small_font)
        self.text("JUMP   W / SPACE       SLIDE   S", 248, 644, (188, 207, 218), self.small_font)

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
