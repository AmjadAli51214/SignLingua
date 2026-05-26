# =========================
# Updated code for English + Urdu display with proper font and reshaping
# =========================
#arabic-reshaper-3.0.1
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import cv2
import tensorflow as tf
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import arabic_reshaper
from bidi.algorithm import get_display
from predictor import CLASS_NAMES

# =========================
# LOAD TFLITE MODEL
# =========================

interpreter = tf.lite.Interpreter(model_path="psl_convnext.tflite")
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# =========================
# CLASSES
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
# FONT SETUP
# =========================

try:
    font_urdu    = ImageFont.truetype("arial.ttf", 32)
    font_english = ImageFont.truetype("arial.ttf", 26)
except:
    font_urdu    = ImageFont.load_default()
    font_english = ImageFont.load_default()

# =========================
# HELPER: Draw Urdu + English text on frame
# =========================

def draw_text_on_frame(frame, english_text, urdu_text, x, y):
    # Urdu reshape + bidi
    reshaped  = arabic_reshaper.reshape(urdu_text)
    bidi_text = get_display(reshaped)

    pil_img = Image.fromarray(frame)
    draw    = ImageDraw.Draw(pil_img)

    # English — top line
    draw.text(
        (x, y - 60),
        english_text,
        font=font_english,
        fill=(0, 255, 0)
    )

    # Urdu — bottom line
    draw.text(
        (x, y - 28),
        bidi_text,
        font=font_urdu,
        fill=(0, 255, 255)
    )

    return np.array(pil_img)

# =========================
# MEDIAPIPE SETUP
# =========================

base_options = python.BaseOptions(
    model_asset_path='hand_landmarker.task'
)

options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1
)

detector = vision.HandLandmarker.create_from_options(options)

# =========================
# OPEN CAMERA
# =========================

cap = cv2.VideoCapture(0)

print("Camera started — press Q to quit")

while True:

    success, frame = cap.read()

    if not success:
        print("Camera read failed")
        break

    # Mirror view
    frame = cv2.flip(frame, 1)

    # BGR → RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # MediaPipe image
    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )

    # Detect hands
    detection_result = detector.detect(mp_image)

    h, w, _ = frame.shape

    # =========================
    # HAND FOUND
    # =========================

    if detection_result.hand_landmarks:

        x_list = []
        y_list = []

        for hand_landmarks in detection_result.hand_landmarks:
            for landmark in hand_landmarks:
                x = int(landmark.x * w)
                y = int(landmark.y * h)
                x_list.append(x)
                y_list.append(y)

                # Draw landmark dots
                cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)

        # =========================
        # ROI BOX
        # =========================

        x_min = max(min(x_list) - 30, 0)
        y_min = max(min(y_list) - 30, 0)
        x_max = min(max(x_list) + 30, w)
        y_max = min(max(y_list) + 30, h)

        # Draw bounding box
        cv2.rectangle(
            frame,
            (x_min, y_min),
            (x_max, y_max),
            (0, 255, 0),
            2
        )

        # =========================
        # CROP + PREPROCESS ROI
        # =========================

        roi = rgb_frame[y_min:y_max, x_min:x_max]

        if roi.size != 0:

            roi_resized = cv2.resize(roi, (224, 224))
            roi_float   = np.array(roi_resized, dtype=np.float32)
            roi_batch   = np.expand_dims(roi_float, axis=0)

            # =========================
            # TFLITE INFERENCE
            # =========================

            interpreter.set_tensor(
                input_details[0]['index'],
                roi_batch
            )

            interpreter.invoke()

            output = interpreter.get_tensor(
                output_details[0]['index']
            )

            predicted_class = int(np.argmax(output))
            confidence      = float(np.max(output))
            label = CLASS_NAMES[predicted_class]

            # Terminal print
            print(
                f"English: {label['english']:12} | "
                f"Urdu: {label['urdu']:4} | "
                f"Confidence: {confidence:.4f}"
            )

            # =========================
            # SHOW TEXT ON FRAME
            # =========================

            english_display = f"{label['english']} ({confidence:.2f})"
            urdu_display    = label['urdu']

            # Only draw if confidence is reasonable
            if confidence > 0.4:
                frame = draw_text_on_frame(
                    frame,
                    english_display,
                    urdu_display,
                    x_min,
                    y_min
                )

    else:
        # No hand detected
        cv2.putText(
            frame,
            "No hand detected",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )

    # =========================
    # SHOW WINDOW
    # =========================

    cv2.imshow("PSL Realtime Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# =========================
# CLEANUP
# =========================

cap.release()
cv2.destroyAllWindows()
print("Done")