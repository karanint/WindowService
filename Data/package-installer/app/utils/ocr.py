import cv2
from paddleocr import PaddleOCR
import os
from datetime import datetime
import pytesseract
from ultralytics import YOLO
import numpy as np
import re
import requests  # for optional API validation

# Fix PaddleOCR oneDNN error
os.environ["FLAGS_use_mkldnn"] = "0"
os.environ["FLAGS_call_stack_level"] = "0"

pytesseract.pytesseract.tesseract_cmd = r"C:\Programs\Tesseract-OCR\tesseract.exe"

# ────────────────────────────────────────────────────────────────
# RTO Database (State -> list of valid district codes)
# Add more as needed from official sources
# ────────────────────────────────────────────────────────────────
RTO_DATABASE = {
    "RJ": ["01", "02", "03", "04", "05", "06", "07", "08", "09", "10",
           "11", "12", "13", "14", "15", "16", "17", "18", "19", "20",
           "21", "22", "23", "24", "25", "26", "27", "28", "29", "30",
           "31", "32", "33", "34", "35", "36", "37", "38", "39", "40",
           "41", "42", "43", "44", "45", "46", "47", "48", "49", "50"],
    "DL": ["01", "02", "03", "04", "05", "06", "07", "08", "09", "10"],
    "MH": ["01", "02", "03", "04", "05", "06", "07", "08", "09", "10",
           "11", "12", "13", "14", "15", "16", "17", "18", "19", "20",
           "21", "22", "23", "24", "25", "26", "27", "28", "29", "30"],
    "UP": ["01", "02", "03", "04", "05", "06", "07", "08", "09", "10",
           "11", "12", "13", "14", "15", "16", "17", "18", "19", "20",
           "21", "22", "23", "24", "25", "26", "27", "28", "29", "30",
           "31", "32", "33", "34", "35", "36", "37", "38", "39", "40",
           "41", "42", "43", "44", "45", "46", "47", "48", "49", "50",
           "51", "52", "53", "54", "55", "56", "57", "58", "59", "60",
           "61", "62", "63", "64", "65", "66", "67", "68", "69", "70",
           "71", "72", "73", "74", "75", "76", "77", "78", "79", "80"],
    "BH": ["01", "02", "03", "04", "05", "06", "07", "08", "09", "10"]  # Bharat series
}

# Recognised Indian plate patterns
PLATE_PATTERNS = {
    "standard": re.compile(r'^[A-Z]{2}\d{2}[A-Z]{2}\d{4}$'),      # RJ06GD9167
    "bharat":   re.compile(r'^\d{2}[A-Z]{2}\d{4}[A-Z]{2}$'),     # 21BH1234AB
    "military": re.compile(r'^[A-Z]{2}\d{2}[A-Z]\d{4}[A-Z]$')     # KA01A1234Z
}

class OCREngine:
    def __init__(self):
        self.pytesseract_config = "--oem 3 --psm 8 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
        self.paddle_ocr = PaddleOCR(
            use_angle_cls=True,
            lang="en",
            enable_mkldnn=False
        )
        self.license_plate_detector = YOLO('app/models/license_plate_detector.pt')

    # ──────────────────────────────────────────────
    # STATIC HELPERS
    # ──────────────────────────────────────────────

    @staticmethod
    def save_image(folder_name, image_name, image):
        directory_path = os.path.join("C:\\Application\\media\\ANPR", folder_name)
        full_path = os.path.join(directory_path, datetime.now().strftime('%Y-%m-%d'))
        if not os.path.exists(full_path):
            os.makedirs(full_path)
        file_path = os.path.join(full_path, f"{image_name}.jpg")
        cv2.imwrite(file_path, image)
        return ""
        # return file_path

    # ──────────────────────────────────────────────
    # PREPROCESSING
    # ──────────────────────────────────────────────

    def preprocess(self, frame):
        """Enhance image contrast for plate detection"""
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        enhanced = cv2.merge([l, a, b])
        enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
        return enhanced

    def preprocess_for_ocr(self, image):
        """
        Preprocess plate crop for Tesseract.
        Keep it simple — over-processing hurts more than it helps.
        """
        # Step 1: Upscale to minimum 400px wide
        h, w = image.shape[:2]
        if w < 400:
            scale = 400 / w
            image = cv2.resize(
                image,
                (int(w * scale), int(h * scale)),
                interpolation=cv2.INTER_CUBIC
            )

        # Step 2: Grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Step 3: Mild CLAHE
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)

        # Step 4: Mild sharpen only
        kernel = np.array([[0, -1,  0],
                           [-1,  5, -1],
                           [0, -1,  0]])
        gray = cv2.filter2D(gray, -1, kernel)

        # Step 5: White border padding
        padded = cv2.copyMakeBorder(
            gray, 10, 10, 10, 10,
            cv2.BORDER_CONSTANT, value=255
        )

        return padded

    def deskew_plate(self, plate_crop):
        """Correct angle of detected plate"""
        try:
            gray = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY)
            _, thresh = cv2.threshold(gray, 0, 255,
                                      cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            coords = np.column_stack(np.where(thresh > 0))
            if len(coords) == 0:
                return plate_crop
            angle = cv2.minAreaRect(coords)[-1]
            if angle < -45:
                angle = 90 + angle
            if abs(angle) < 1:
                return plate_crop
            (h, w) = plate_crop.shape[:2]
            center = (w // 2, h // 2)
            M = cv2.getRotationMatrix2D(center, angle, 1.0)
            return cv2.warpAffine(
                plate_crop, M, (w, h),
                flags=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_REPLICATE
            )
        except Exception as e:
            print(f"[deskew_plate] Error: {e}")
            return plate_crop

    # ──────────────────────────────────────────────
    # TEXT CLEANING & VALIDATION (ENHANCED)
    # ──────────────────────────────────────────────

    def clean_plate_text(self, text):
        """Basic cleaning: remove non-alphanumeric and convert to uppercase"""
        if not text:
            return ""
        return re.sub(r'[^A-Z0-9]', '', text.upper())

    def validate_indian_plate(self, text):
        """Check if text matches any known Indian plate format"""
        if not text:
            return False
        for pattern in PLATE_PATTERNS.values():
            if pattern.match(text):
                return True
        return False

    def correct_indian_vrn(self, raw_vrn: str) -> str:
        """
        Advanced correction for Indian number plates.
        Handles confusion matrix (D↔0, B↔8, etc.) and enforces format.
        """
        raw_vrn = self.clean_plate_text(raw_vrn)
        if not raw_vrn:
            return ""

        # ------------------------------------------------------------------
        # 1. Try to fix length – remove extra characters or pad intelligently
        # ------------------------------------------------------------------
        # Standard Indian plates are 10 characters (AA99AA9999)
        # BH series are also 10 (99AA9999AA)
        if len(raw_vrn) > 10:
            # If too long, keep only first 10 (most likely correct)
            raw_vrn = raw_vrn[:10]
        elif len(raw_vrn) < 10:
            # If too short, try to pad with plausible characters?
            # We'll leave as is and let correction handle missing chars.
            pass

        # ------------------------------------------------------------------
        # 2. Apply position‑aware confusion correction
        # ------------------------------------------------------------------
        # Confusion map: character -> list of possible corrections
        confusion = {
            '0': ['D', 'O', 'Q'],
            'O': ['0', 'D'],
            'D': ['0', 'O'],
            '8': ['B'],
            'B': ['8'],
            '5': ['S'],
            'S': ['5'],
            '1': ['I', 'L'],
            'I': ['1'],
            'L': ['1'],
            '2': ['Z'],
            'Z': ['2'],
            '6': ['G'],
            'G': ['6'],
            '9': ['Q'],
            'Q': ['9', '0']
        }

        chars = list(raw_vrn)
        # Positions: 0,1 = letters; 2,3 = digits; 4,5 = letters; 6..9 = digits
        letter_positions = {0, 1, 4, 5}
        digit_positions = {2, 3, 6, 7, 8, 9}

        for i in range(len(chars)):
            ch = chars[i]
            if i in letter_positions and not ch.isalpha():
                if ch in confusion:
                    for candidate in confusion[ch]:
                        if candidate.isalpha():
                            chars[i] = candidate
                            break
            elif i in digit_positions and not ch.isdigit():
                if ch in confusion:
                    for candidate in confusion[ch]:
                        if candidate.isdigit():
                            chars[i] = candidate
                            break

        corrected = ''.join(chars)

        # ------------------------------------------------------------------
        # 3. Semantic validation using RTO database
        # ------------------------------------------------------------------
        # Check if corrected plate matches standard 10‑character format
        match = PLATE_PATTERNS["standard"].match(corrected)
        if match:
            state_code = corrected[:2]
            rto_num = corrected[2:4]
            # If state exists in DB and RTO number is valid, keep it
            if state_code in RTO_DATABASE and rto_num in RTO_DATABASE[state_code]:
                return corrected
            else:
                # Try to correct RTO number (e.g., "01" instead of "1")
                if rto_num.isdigit():
                    rto_num_fixed = f"{int(rto_num):02d}"
                    if state_code in RTO_DATABASE and rto_num_fixed in RTO_DATABASE[state_code]:
                        corrected = state_code + rto_num_fixed + corrected[4:]
                        return corrected
                # If still invalid, fall back to format‑only correction
                return corrected

        # If not standard, maybe it's BH series
        match_bh = PLATE_PATTERNS["bharat"].match(corrected)
        if match_bh:
            # BH series example: 21BH1234AB – no extra validation needed
            return corrected

        # If no pattern matched, return the raw corrected string (might still be wrong)
        return corrected if len(corrected) == 10 else raw_vrn

    # Optional: Internet‑based validation using VAHAN API (comment until you have API key)
    def validate_with_vahan_api(self, number_plate):
        """
        Call external API to confirm the plate exists.
        Replace with actual API endpoint – this is a placeholder.
        """
        # api_key = "YOUR_RAPIDAPI_KEY"
        # url = f"https://indian-vehicle-info-by-vehicle-registration-number.p.rapidapi.com/getVehicleInfo/{number_plate}"
        # headers = {"X-RapidAPI-Key": api_key}
        # try:
        #     response = requests.get(url, headers=headers, timeout=5)
        #     if response.status_code == 200 and response.json().get('success'):
        #         return response.json()['registrationNumber']
        # except Exception as e:
        #     print(f"API error: {e}")
        return None

    # ──────────────────────────────────────────────
    # PLATE DETECTION
    # ──────────────────────────────────────────────

    def detect_number(self, image_path):
        """
        Detect and return best license plate crop.
        Returns: (plate_crop, best_score) or (None, 0)
        """
        frame = cv2.imread(image_path)
        if frame is None:
            print(f"[detect_number] Could not read image: {image_path}")
            return None, 0

        frame = cv2.resize(frame, (1280, 720))
        h, w = frame.shape[:2]

        # Skip black dead zone on left
        roi_x1 = int(w * 0.25)
        roi = frame[0:h, roi_x1:w]
        roi_enhanced = self.preprocess(roi)

        best_score = 0
        best_box = None

        for input_roi, x_offset in [
            (roi_enhanced, roi_x1),
            (roi, roi_x1),
            (frame, 0)
        ]:
            results = self.license_plate_detector(input_roi, verbose=False)[0]

            for box, score, cls in zip(
                results.boxes.xyxy,
                results.boxes.conf,
                results.boxes.cls
            ):
                score = float(score)
                if score < 0.3:
                    continue

                x1, y1, x2, y2 = map(int, box)
                x1 += x_offset
                x2 += x_offset
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)

                crop_w, crop_h = x2 - x1, y2 - y1
                if crop_w < 30 or crop_h < 10:
                    continue
                if crop_w > w * 0.9 or crop_h > h * 0.9:
                    continue

                if score > best_score:
                    best_score = score
                    best_box = (x1, y1, x2, y2)

            if best_score >= 0.5:
                break

        plate_crop = None
        if best_box is not None:
            x1, y1, x2, y2 = best_box
            pad = 5
            x1 = max(0, x1 - pad)
            y1 = max(0, y1 - pad)
            x2 = min(w, x2 + pad)
            y2 = min(h, y2 + pad)

            plate_crop = frame[y1:y2, x1:x2]
            # plate_crop = self.deskew_plate(plate_crop)  # uncomment if needed

            ph, pw = plate_crop.shape[:2]
            if pw < 200:
                scale = 200 / pw
                plate_crop = cv2.resize(
                    plate_crop,
                    (160, 80),
                    interpolation=cv2.INTER_CUBIC
                )

            print(f"[detect_number] Detected | Score: {best_score:.2f} | Box: {best_box}")
        else:
            print("[detect_number] No plate detected.")
            return None, 0

        return plate_crop, best_score

    # ──────────────────────────────────────────────
    # OCR ENGINES
    # ──────────────────────────────────────────────

    def engine_2(self, image):
        """Tesseract OCR"""
        try:
            #processed = self.preprocess_for_ocr(image)
            resize_image = cv2.resize(image, (150, 60), interpolation=cv2.INTER_CUBIC)
            raw = pytesseract.image_to_string(
                resize_image,
                config= "--psm 13 -l numberPlate -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789%@#$"
            ).strip()
            cleaned = self.clean_plate_text(raw)
            print(f"[Tesseract] Raw: '{raw}' → Cleaned: '{cleaned}'")
            return cleaned
        except Exception as e:
            print(f"[Tesseract] Error: {e}")
            return ""

    def engine_paddle(self, image, flag=True):
        """
        PaddleOCR — handles both image array and file path.
        If flag=False, image can be a file path (str). It will be resized for speed.
        """
        try:
            # --- If a file path is given (flag=False case) ---
            if not flag and isinstance(image, str):
                # Read image and resize to a reasonable size (max 1280px width)
                img = cv2.imread(image)
                if img is None:
                    print("[PaddleOCR] Cannot read image from path")
                    return ""
                h, w = img.shape[:2]
                max_width = 1280
                if w > max_width:
                    scale = max_width / w
                    new_w = max_width
                    new_h = int(h * scale)
                    img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
                # Now use the resized image for OCR
                ocr_result = self.paddle_ocr.predict(img)
            else:
                # Normal case: image is a numpy array
                if flag:
                    # Resize to landscape for better recognition
                    img = cv2.resize(image, (160, 80), interpolation=cv2.INTER_CUBIC)
                else:
                    img = image
                ocr_result = self.paddle_ocr.predict(img)

            # --- Parse result (same as before) ---
            if not ocr_result:
                return ""
            number_str = ""
            first = ocr_result[0]

            if isinstance(first, dict) and 'rec_texts' in first:
                texts = first['rec_texts']
                scores = first.get('rec_scores', [1.0] * len(texts))
                for text, score in zip(texts, scores):
                    if score > 0.5:
                        number_str += text
                print(f"[PaddleOCR] v3 texts: {texts} scores: {scores}")
            elif isinstance(first, list):
                for line in first:
                    if line and len(line) >= 2:
                        text, conf = line[1][0], line[1][1]
                        if conf > 0.5:
                            number_str += text
                print(f"[PaddleOCR] v2 result: {number_str}")

            cleaned = self.clean_plate_text(number_str)
            print(f"[PaddleOCR] Raw: '{number_str}' → Cleaned: '{cleaned}'")
            return cleaned

        except Exception as e:
            print(f"[PaddleOCR] Error: {e}")
            return ""

    # ──────────────────────────────────────────────
    # MAIN ENGINE
    # ──────────────────────────────────────────────

    def engine(self, image_path, tran_number):
        try:
            plate_crop, score = self.detect_number(image_path)
            print(f"[engine] Detection score: {score:.2f}")
            if plate_crop is None:
                # No plate detected – fallback to Paddle on full image, but with a timeout and resizing
                # print("[engine] No plate crop – running Paddle on full image (resized & timed)")
                # try:
                #     # Use concurrent.futures to enforce a timeout (e.g., 5 seconds)
                #     import concurrent.futures
                #     with concurrent.futures.ThreadPoolExecutor() as executor:
                #         future = executor.submit(self.engine_paddle, image_path, False)
                #         paddle_result = future.result(timeout=5)  # 8 seconds max
                # except concurrent.futures.TimeoutError:
                #     print("[engine] Paddle OCR timed out on full image")
                #     paddle_result = ""
                # except Exception as e:
                #     print(f"[engine] Paddle OCR error: {e}")
                #     paddle_result = ""

                # if paddle_result and len(paddle_result) >= 6:  # at least plausible plate length
                #     # Plate crop is None – we cannot save it. Save a blank or skip save.
                #     # For consistency, return without image path.
                #     return {
                #         "text": paddle_result,
                #         "score": score,
                #         "image_path": ""   # no crop to save
                #     }
                return {
                        "text": "",
                        "score": 0,
                        "image_path": ""   # no crop to save
                    }

            # --- Plate crop exists – normal flow ---
            image_path_saved = OCREngine.save_image("LPImages", tran_number, plate_crop)

            # Try Tesseract first
            tesseract_result = self.engine_2(plate_crop)
            print(f"[engine] Tesseract: '{tesseract_result}' | Valid: {self.validate_indian_plate(tesseract_result)}")

            if tesseract_result and self.validate_indian_plate(tesseract_result):
                corrected = self.correct_indian_vrn(tesseract_result)
                return {
                    "text": corrected,
                    "score": score,
                    "image_path": image_path_saved
                }

            # Fallback to Paddle on the crop
            paddle_result = self.engine_paddle(plate_crop, flag=True)
            print(f"[engine] Paddle: '{paddle_result}' | Valid: {self.validate_indian_plate(paddle_result)}")

            if paddle_result and self.validate_indian_plate(paddle_result):
                corrected = self.correct_indian_vrn(paddle_result)
                return {
                    "text": corrected,
                    "score": score,
                    "image_path": image_path_saved
                }

            # Pick the best among the two
            final_text = max(
                [tesseract_result, paddle_result],
                key=lambda x: len(x) if x else 0
            )
            corrected = self.correct_indian_vrn(final_text) if final_text else "*NR*"

            # Low confidence handling
            if (int(float(score) * 100) < 60) or (corrected == "*NR*"):
                plate_again_read = cv2.imread(image_path)
                if plate_again_read is not None:
                    resized_plate = cv2.resize(plate_again_read, (160, 80), interpolation=cv2.INTER_CUBIC)
                    paddle_result2 = self.engine_paddle(resized_plate, flag=True)
                    print(f"[engine] Low confidence fallback on full image crop: '{paddle_result2}'")
                    if paddle_result2:
                        corrected = self.correct_indian_vrn(paddle_result2)

            return {
                "text": corrected,
                "score": score,
                "image_path": image_path_saved
            }

        except Exception as e:
            print(f"[engine] Error: {e}")
            return {
                "text": "",
                "score": 0,
                "image_path": ""
            }


# ──────────────────────────────────────────────
# TEST
# ──────────────────────────────────────────────

if __name__ == "__main__":
    ocr_engine = OCREngine()
    # Actual OCR pipeline
    image_path = r"D:\Gitlab-Projects\FastAPI\ANPR\Images\AP40DR0165.jpg"
    result = ocr_engine.engine(image_path=image_path, tran_number="test")
    print("\nFinal OCR Result:", result)