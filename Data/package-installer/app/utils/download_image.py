import requests
from requests.auth import HTTPDigestAuth
import cv2
import numpy as np
import os
from datetime import datetime
save_folder = "C:\\Application\\media\\ANPR\\CameraSnapshots"

def read_frame_http(url, username, password, speed, camera_ip):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    try:
        print(f"http : {url}")
        response = requests.get(url, auth=HTTPDigestAuth(username, password), stream=True, timeout=5, verify=False)
        if response.status_code == 200:
            img_array = np.frombuffer(response.content, dtype=np.uint8)
            vehicle_image = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
            if vehicle_image is None:
                return None
            current_date = datetime.now().strftime("%Y-%m-%d")
            full_path = os.path.join(save_folder, current_date, camera_ip)
            os.makedirs(full_path, exist_ok=True)
            filename = f"snapshot_{camera_ip}_{int(speed)}_{timestamp}.jpg"
            filepath = os.path.join(full_path, filename)
            cv2.imwrite(filepath, vehicle_image)
            return filepath
        else:
            print(f"❌ Failed to fetch image, HTTP Status: {response.status_code}")
    except requests.exceptions.Timeout:
        print("⏳ Timeout while fetching camera snapshot")
    except Exception as e:
        print("⚠ Error fetching snapshot:", e)
    return None
