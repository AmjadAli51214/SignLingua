import cv2
import numpy as np
import threading
import time
from PIL import Image, ImageDraw, ImageFont
import arabic_reshaper
from bidi.algorithm import get_display
from predictor import SignPredictor
from collections import Counter

class CameraModule:

    def __init__(self, on_prediction=None, on_stack_update=None):
        """
        on_prediction   : callback jab stable prediction aaye
        on_stack_update : callback jab stack update ho
        """
        self.predictor       = None
        self.cap             = None
        self.running         = False
        self.loading         = True
        self.current_frame   = None
        self.lock            = threading.Lock()

        # Stack system
        self.stack           = []
        self.MAX_STACK       = 20
        self.last_added      = None
        self.last_added_time = 0
        self.ADD_COOLDOWN    = 2.0  # seconds between same letter add

        # Callbacks
        self.on_prediction   = on_prediction
        self.on_stack_update = on_stack_update

        # Language
        self.language        = "urdu"

        # Font setup
        self._setup_fonts()

        print("CameraModule initialized")

    # =========================
    # FONT SETUP
    # =========================
    def _setup_fonts(self):
        try:
            self.font_urdu    = ImageFont.truetype("arial.ttf", 28)
            self.font_english = ImageFont.truetype("arial.ttf", 22)
            self.font_stack   = ImageFont.truetype("arial.ttf", 24)
        except:
            self.font_urdu    = ImageFont.load_default()
            self.font_english = ImageFont.load_default()
            self.font_stack   = ImageFont.load_default()

    # =========================
    # START CAMERA
    # =========================
    def start(self, language="urdu"):
        self.language = language
        self.loading  = True
        self.running  = True

        # Load predictor in background thread
        thread = threading.Thread(
            target=self._load_and_run,
            daemon=True
        )
        thread.start()

    # =========================
    # LOAD MODEL THEN RUN
    # =========================
    def _load_and_run(self):
        try:
            # Load predictor
            self.predictor = SignPredictor()
            self.cap       = cv2.VideoCapture(0)

            if not self.cap.isOpened():
                print("Camera not found")
                self.running = False
                return

            self.loading = False
            print("Camera ready")

            # Start frame loop
            self._frame_loop()

        except Exception as e:
            print(f"Camera error: {e}")
            self.running = False

    # =========================
    # FRAME LOOP
    # =========================
    def _frame_loop(self):
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                continue

            frame = cv2.flip(frame, 1)

            result = self.predictor.predict(frame)

            if result:
                frame = self._draw_on_frame(frame, result)

                # Auto add to stack if stable
                if result['stable'] and result['confidence'] > 0.65:
                    self._try_add_to_stack(result)

                # Callback
                if self.on_prediction:
                    self.on_prediction(result)

            # Draw stack on frame
            frame = self._draw_stack(frame)

            # Draw LLaMA suggestion if any
            if hasattr(self, 'llama_suggestion') and self.llama_suggestion:
                frame = self._draw_suggestion(frame)

            with self.lock:
                self.current_frame = frame.copy()

            time.sleep(0.03)  # ~30 FPS

    # =========================
    # DRAW PREDICTION ON FRAME
    # =========================
    def _draw_on_frame(self, frame, result):
        h, w, _ = frame.shape

        # Draw landmarks
        for (x, y) in result['landmarks']:
            cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)

        # Draw bounding boxes
        for (x_min, y_min, x_max, y_max) in result['boxes']:
            color = (0, 255, 0) if result['stable'] else (0, 165, 255)
            cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), color, 2)

        # Draw prediction text using PIL
        english_text = f"{result['english']} ({result['confidence']:.2f})"
        urdu_text    = result['urdu']

        pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        draw    = ImageDraw.Draw(pil_img)

        # English text
        draw.text(
            (10, 10),
            english_text,
            font=self.font_english,
            fill=(0, 255, 0)
        )

        # Urdu text
        reshaped  = arabic_reshaper.reshape(urdu_text)
        bidi_text = get_display(reshaped)
        draw.text(
            (10, 40),
            bidi_text,
            font=self.font_urdu,
            fill=(0, 255, 255)
        )

        # Stable indicator
        if result['stable']:
            draw.text(
                (10, 75),
                "✓ Stable",
                font=self.font_english,
                fill=(0, 255, 0)
            )

        frame = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        return frame

    # =========================
    # DRAW STACK ON FRAME
    # =========================
    def _draw_stack(self, frame):
        if not self.stack:
            return frame

        h, w, _ = frame.shape

        # Build stack text
        urdu_letters    = " + ".join([s['urdu']    for s in self.stack])
        english_letters = " + ".join([s['english'] for s in self.stack])

        pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        draw    = ImageDraw.Draw(pil_img)

        # Background box top-right
        box_x = w - 320
        box_y = 10
        draw.rectangle(
            [box_x - 10, box_y - 5, w - 10, box_y + 65],
            fill=(0, 0, 0, 180)
        )

        # English stack
        draw.text(
            (box_x, box_y),
            f"Stack: {english_letters}",
            font=self.font_english,
            fill=(255, 255, 255)
        )

        # Urdu stack
        reshaped  = arabic_reshaper.reshape(urdu_letters)
        bidi_text = get_display(reshaped)
        draw.text(
            (box_x, box_y + 28),
            bidi_text,
            font=self.font_stack,
            fill=(0, 255, 255)
        )

        frame = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        return frame

    # =========================
    # DRAW LLAMA SUGGESTION
    # =========================
    def _draw_suggestion(self, frame):
        h, w, _ = frame.shape

        pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        draw    = ImageDraw.Draw(pil_img)

        # Background bottom
        draw.rectangle(
            [0, h - 80, w, h],
            fill=(0, 0, 0, 200)
        )

        suggestion = self.llama_suggestion[:80] + "..." \
            if len(self.llama_suggestion) > 80 \
            else self.llama_suggestion

        reshaped  = arabic_reshaper.reshape(suggestion)
        bidi_text = get_display(reshaped)

        draw.text(
            (10, h - 70),
            "🤖 " + bidi_text,
            font=self.font_english,
            fill=(255, 255, 100)
        )

        frame = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        return frame

    # =========================
    # STACK MANAGEMENT
    # =========================
    def _try_add_to_stack(self, result):
        """Add to stack with cooldown to avoid duplicate spam"""
        now    = time.time()
        name   = result['english']

        if (name == self.last_added and
                now - self.last_added_time < self.ADD_COOLDOWN):
            return

        if len(self.stack) >= self.MAX_STACK:
            return

        self.stack.append({
            'english': result['english'],
            'urdu'   : result['urdu']
        })

        self.last_added      = name
        self.last_added_time = now

        print(f"Stack: {[s['urdu'] for s in self.stack]}")

        if self.on_stack_update:
            self.on_stack_update(self.stack.copy())

    def add_to_stack_manual(self, result):
        """Manual add from button press"""
        if not result or len(self.stack) >= self.MAX_STACK:
            return
        self.stack.append({
            'english': result['english'],
            'urdu'   : result['urdu']
        })
        if self.on_stack_update:
            self.on_stack_update(self.stack.copy())

    def clear_stack(self):
        self.stack = []
        self.last_added      = None
        self.last_added_time = 0
        if self.on_stack_update:
            self.on_stack_update([])

    def get_stack(self):
        return self.stack.copy()

    def set_llama_suggestion(self, text):
        self.llama_suggestion = text

    # =========================
    # GET CURRENT FRAME
    # =========================
    def get_frame(self):
        with self.lock:
            if self.current_frame is not None:
                return self.current_frame.copy()
        return None

    # =========================
    # STOP CAMERA
    # =========================
    def stop(self):
        self.running = False
        time.sleep(0.1)
        if self.cap:
            self.cap.release()
        self.current_frame = None
        print("Camera stopped")