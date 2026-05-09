import base64

import cv2
from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse
import os
from datetime import datetime
import time
import re
from dotenv import load_dotenv

from app.utils.ocr import OCREngine
from app.utils.download_image import read_frame_http

load_dotenv()  # Load .env file

router = APIRouter()

ocr_engine = OCREngine()
recent_plates = {}
DUPLICATE_TIMEOUT = 10  # seconds


@router.get("/predict-ocr/")
async def process_image():
    global recent_plates

    camera_url = os.getenv("CAMERA_URL")
    username = os.getenv("CAMERA_USERNAME")
    password = os.getenv("CAMERA_PASSWORD")
    channel = os.getenv("CAMERA_CHANNEL")
    ip = os.getenv("CAMERA_IP")

    try:
        # Validate config
        if not all([camera_url, username, password, channel, ip]):
            raise HTTPException(status_code=500, detail="Missing camera configuration")

        # Capture image (must return file path)
        capture_status = read_frame_http(
            camera_url, username, password, channel, ip
        )
        # capture_status = r"D:\Gitlab-Projects\FastAPI\ANPR\Image1.png"
        if capture_status is None:
            raise HTTPException(status_code=500, detail="Failed to capture image")

        # Run OCR
        data = ocr_engine.engine(capture_status, "image_name")

        print(f"OCR Result: {data}")  # Debug log

        # Handle OCR failure
        if not isinstance(data, dict):
            # if os.path.exists(capture_status):
            #     os.remove(capture_status)
            return JSONResponse(content={
            "vrn": "",
            "Motor_image_npr": "",   # ✅ now valid (string path)
            "confidence_score": 0
        })

        text = data.get("text", "")
        score = data.get("score", 0)
        image_path = data.get("image_path", "")

        # Clean text
        text = re.sub(r'[^A-Z0-9]', '', text.upper())

        if not text:
            if os.path.exists(capture_status):
                os.remove(capture_status)
            return JSONResponse(content={
            "vrn": "",
            "Motor_image_npr": "",   # ✅ now valid (string path)
            "confidence_score": 0
        })

        current_time = time.time()

        # Save plate timestamp
        recent_plates[text] = current_time

        # Cleanup old entries
        recent_plates = {
            plate: t for plate, t in recent_plates.items()
            if current_time - t < DUPLICATE_TIMEOUT
        }

        # Delete temp image
        # if os.path.exists(capture_status):
        #     os.remove(capture_status)

        # Final response
        return JSONResponse(content={
            "vrn": text,
            "Motor_image_npr": image_path,   # ✅ now valid (string path)
            "confidence_score": score
        })

    except Exception as e:
        print("Error processing image:", e)
        raise HTTPException(status_code=500, detail="Error processing image")