import tensorflow as tf
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from collections import Counter

# =========================
# CLASS NAMES
# =========================
CLASS_NAMES = [
    {"id": 0,  "english": "1-Hay",    "urdu": "ہ"},
    {"id": 1,  "english": "2-Hay",    "urdu": "ھ"},
    {"id": 2,  "english": "Ain",      "urdu": "ع"},
    {"id": 3,  "english": "Alif",     "urdu": "ا"},
    {"id": 4,  "english": "Alifmad",  "urdu": "آ"},
    {"id": 5,  "english": "Aray",     "urdu": "ڑ"},
    {"id": 6,  "english": "Bay",      "urdu": "ب"},
    {"id": 7,  "english": "Byeh",     "urdu": "بھ"},
    {"id": 8,  "english": "Chay",     "urdu": "چ"},
    {"id": 9,  "english": "Cyeh",     "urdu": "ث"},
    {"id": 10, "english": "Daal",     "urdu": "ڈ"},
    {"id": 11, "english": "Dal",      "urdu": "د"},
    {"id": 12, "english": "Dochahay", "urdu": "چھ"},
    {"id": 13, "english": "Fay",      "urdu": "ف"},
    {"id": 14, "english": "Gaaf",     "urdu": "گ"},
    {"id": 15, "english": "Ghain",    "urdu": "غ"},
    {"id": 16, "english": "Hamza",    "urdu": "ء"},
    {"id": 17, "english": "Jeem",     "urdu": "ج"},
    {"id": 18, "english": "Kaf",      "urdu": "ک"},
    {"id": 19, "english": "Khay",     "urdu": "خ"},
    {"id": 20, "english": "Kiaf",     "urdu": "ق"},
    {"id": 21, "english": "Lam",      "urdu": "ل"},
    {"id": 22, "english": "Meem",     "urdu": "م"},
    {"id": 23, "english": "Nuun",     "urdu": "ن"},
    {"id": 24, "english": "Nuungh",   "urdu": "ں"},
    {"id": 25, "english": "Pay",      "urdu": "پ"},
    {"id": 26, "english": "Ray",      "urdu": "ر"},
    {"id": 27, "english": "Say",      "urdu": "س"},
    {"id": 28, "english": "Seen",     "urdu": "ش"},
    {"id": 29, "english": "Sheen",    "urdu": "ص"},
    {"id": 30, "english": "Suad",     "urdu": "ض"},
    {"id": 31, "english": "Taay",     "urdu": "ٹ"},
    {"id": 32, "english": "Tay",      "urdu": "ت"},
    {"id": 33, "english": "Tuey",     "urdu": "ط"},
    {"id": 34, "english": "Wao",      "urdu": "و"},
    {"id": 35, "english": "Zaal",     "urdu": "ذ"},
    {"id": 36, "english": "Zaey",     "urdu": "ظ"},
    {"id": 37, "english": "Zay",      "urdu": "ز"},
    {"id": 38, "english": "Zuad",     "urdu": "ض"},
    {"id": 39, "english": "Zuey",     "urdu": "ژ"},
]

# =========================
# PREDICTOR CLASS
# =========================
class SignPredictor:

    def __init__(self):
        # TFLite Model load
        self.interpreter = tf.lite.Interpreter(
            model_path="psl_convnext.tflite"
        )
        self.interpreter.allocate_tensors()
        self.input_details  = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()

        # MediaPipe setup — num_hands=2 for stability
        base_options = python.BaseOptions(
            model_asset_path="hand_landmarker.task"
        )
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            num_hands=2,          # changed from 1 to 2
            min_hand_detection_confidence=0.6,
            min_hand_presence_confidence=0.6,
            min_tracking_confidence=0.6
        )
        self.detector = vision.HandLandmarker.create_from_options(options)

        # Majority voting buffer
        self.buffer      = []
        self.BUFFER_SIZE = 15

        print("Predictor loaded OK")

    # =========================
    # PREDICT FROM FRAME
    # =========================
    def predict(self, bgr_frame):
        """
        Input  : BGR frame from OpenCV
        Output : {
            'english': str,
            'urdu'   : str,
            'confidence': float,
            'stable' : bool,
            'boxes'  : list of (x_min,y_min,x_max,y_max),
            'landmarks': list of (x,y) points
        }
        Returns None if no hand found
        """
        h, w, _ = bgr_frame.shape
        rgb = bgr_frame[:, :, ::-1].copy()  # BGR → RGB

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        result = self.detector.detect(mp_image)

        if not result.hand_landmarks:
            self.buffer.clear()
            return None

        all_points   = []
        all_boxes    = []
        best_conf    = -1
        best_label   = None

        # Process each detected hand
        for hand_landmarks in result.hand_landmarks:

            x_list = [int(lm.x * w) for lm in hand_landmarks]
            y_list = [int(lm.y * h) for lm in hand_landmarks]
            all_points.extend(zip(x_list, y_list))

            # ROI with padding
            x_min = max(min(x_list) - 20, 0)
            y_min = max(min(y_list) - 20, 0)
            x_max = min(max(x_list) + 20, w)
            y_max = min(max(y_list) + 20, h)

            all_boxes.append((x_min, y_min, x_max, y_max))

            # Crop ROI
            roi = rgb[y_min:y_max, x_min:x_max]
            if roi.size == 0:
                continue

            import cv2
            roi = cv2.resize(roi, (224, 224))
            roi = np.array(roi, dtype=np.float32)
            roi = np.expand_dims(roi, axis=0)

            # Inference
            self.interpreter.set_tensor(
                self.input_details[0]['index'], roi
            )
            self.interpreter.invoke()
            output = self.interpreter.get_tensor(
                self.output_details[0]['index']
            )

            conf  = float(np.max(output))
            cls   = int(np.argmax(output))
            label = CLASS_NAMES[cls]

            # Keep highest confidence hand
            if conf > best_conf:
                best_conf  = conf
                best_label = label

        if best_label is None:
            return None

        # Majority voting for stability
        self.buffer.append(best_label['english'])
        if len(self.buffer) > self.BUFFER_SIZE:
            self.buffer.pop(0)

        stable_name = Counter(self.buffer).most_common(1)[0][0]
        stable_label = next(
            c for c in CLASS_NAMES
            if c['english'] == stable_name
        )

        is_stable = (
            len(self.buffer) >= self.BUFFER_SIZE and
            self.buffer.count(stable_name) >= self.BUFFER_SIZE * 0.6
        )

        return {
            'english'   : stable_label['english'],
            'urdu'      : stable_label['urdu'],
            'confidence': best_conf,
            'stable'    : is_stable,
            'boxes'     : all_boxes,
            'landmarks' : all_points,
        }

    def clear_buffer(self):
        self.buffer.clear()