import os
import uuid
import base64
import io
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image
import torch
import numpy as np
import cv2
import sys
from fastapi import Request
import mediapipe as mp

# Thêm đường dẫn tới thư mục chứa U-2-Net
sys.path.append(os.path.abspath("U-2-Net"))
from model import U2NET

app = FastAPI()

MODEL_PATH = os.path.join("U-2-Net", "saved_models", "u2net.pth")

# --- Tải các mô hình cần thiết ---
print("🔄 Loading U²-Net model...")
net = U2NET(3, 1)
if torch.cuda.is_available():
    net.load_state_dict(torch.load(MODEL_PATH))
    net.cuda()
else:
    net.load_state_dict(torch.load(MODEL_PATH, map_location='cpu'))
net.eval()
print("✅ U²-Net model loaded!")

# --- Khởi tạo Mediapipe Pose ---
print("🔄 Initializing Mediapipe Pose...")
mp_pose = mp.solutions.pose
# Chú ý: Khởi tạo mô hình một lần và tái sử dụng nó
pose_detector = mp_pose.Pose(static_image_mode=True, min_detection_confidence=0.5)
print("✅ Mediapipe Pose initialized!")


def remove_head_from_mask(image_np: np.ndarray, mask_np: np.ndarray) -> np.ndarray:
    """
    Sử dụng Mediapipe Pose để xác định vị trí vai và xóa mọi thứ phía trên vai khỏi mask.
    """
    ih, iw, _ = image_np.shape

    # Chuyển ảnh sang RGB vì Mediapipe yêu cầu định dạng này
    image_rgb = cv2.cvtColor(image_np, cv2.COLOR_BGR2RGB)
    results = pose_detector.process(image_rgb)

    if not results.pose_landmarks:
        print("⚠️ Warning: Could not detect human pose. Returning original mask.")
        return mask_np

    landmarks = results.pose_landmarks.landmark
    left_shoulder = landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value]
    right_shoulder = landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value]

    if left_shoulder.visibility < 0.5 or right_shoulder.visibility < 0.5:
        print("⚠️ Warning: Shoulders not clearly visible. Returning original mask.")
        return mask_np

    shoulder_y = (left_shoulder.y + right_shoulder.y) / 2
    cutoff_y_ratio = shoulder_y - 0.05
    cutoff_pixel = max(0, int(cutoff_y_ratio * ih))

    print(f"✅ Shoulders detected. Removing everything above pixel row {cutoff_pixel}.")
    
    new_mask = mask_np.copy()
    new_mask[0:cutoff_pixel, :] = 0

    return new_mask


def generate_mask(image: Image.Image):
    """Tạo mask cho người mẫu và xóa vùng đầu."""
    img_np = np.array(image.convert("RGB"))

    img_tensor = torch.from_numpy(
        (cv2.resize(img_np, (320, 320)) / 255.0).transpose((2, 0, 1))
    ).unsqueeze(0).float()
    
    if torch.cuda.is_available():
        img_tensor = img_tensor.cuda()

    with torch.no_grad():
        d1, *_ = net(img_tensor)
        
    pred = d1[:, 0, :, :].cpu().numpy()[0]
    pred = (pred - pred.min()) / (pred.max() - pred.min())
    
    mask_resized = cv2.resize(pred, (img_np.shape[1], img_np.shape[0]))
    mask_uint8 = (mask_resized * 255).astype(np.uint8)

    final_mask_np = remove_head_from_mask(img_np, mask_uint8)

    result_rgba_np = cv2.cvtColor(img_np, cv2.COLOR_RGB2RGBA)
    result_rgba_np[:, :, 3] = final_mask_np

    return Image.fromarray(result_rgba_np), Image.fromarray(final_mask_np)

def image_to_base64(pil_img, format="PNG"):
    img_byte_arr = io.BytesIO()
    pil_img.save(img_byte_arr, format=format)
    img_byte_arr = img_byte_arr.getvalue()
    return base64.b64encode(img_byte_arr).decode("utf-8")

@app.post("/generate-mask")
async def generate_mask_b64(file: UploadFile = File(...)):
    """
    Endpoint nhận file ảnh, tạo mask chỉ chứa phần thân và trả về kết quả dưới dạng base64.
    """
    try:
        # Đọc nội dung file một cách an toàn
        contents = await file.read()
        
        # Kiểm tra xem file có trống không
        if not contents:
            return JSONResponse(content={"success": False, "error": "Uploaded file is empty"}, status_code=400)
            
        # Mở ảnh từ nội dung vừa đọc
        image = Image.open(io.BytesIO(contents))
    
    except Exception as e:
        return JSONResponse(content={"success": False, "error": f"Could not process uploaded file: {e}"}, status_code=400)

    original_pil_image = Image.open(io.BytesIO(contents)).convert("RGBA")
    original_b64 = image_to_base64(original_pil_image, "PNG")
    # Gọi hàm xử lý ảnh của bạn
    rgba_img, mask_img = generate_mask(image)

    # Trả về kết quả
    rgba_b64 = image_to_base64(rgba_img, "PNG")
    mask_b64 = image_to_base64(mask_img, "PNG")

    return JSONResponse(content={
        "success": True,
        "original_base64": original_b64, 
        "rgba_base64": rgba_b64,
        "mask_base64": mask_b64,
        "format": "PNG"
    })


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=5000)