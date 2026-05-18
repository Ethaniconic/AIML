from ultralytics import YOLO
from PIL import Image
import cv2

model = YOLO("yolov8n.yaml")

model = YOLO("models/yolov8n.pt")

# results = model("https://imgs.search.brave.com/Y_dGRZNBxop5dsYETW0MWPz6wgc_aK93JsVFSuCpoEk/rs:fit:860:0:0:0/g:ce/aHR0cHM6Ly9tZWRp/YS5pc3RvY2twaG90/by5jb20vaWQvMTI0/NzY2NzgyMi9waG90/by90cmFmZmljLWph/bS13aXRoLWNhcnMt/bW9wZWRzLWFuZC1h/dXRvLXJpY2tzaGF3/cy1pbi1hLXJvYWQt/aW4tbmV3LWRlbGhp/LWluLWluZGlhLmpw/Zz9zPTYxMng2MTIm/dz0wJms9MjAmYz1s/NzNzMmwxV3lCVnA3/MXg5aXZlT2Zmd3Q1/LVU3cm94Nm1hbXQx/dGRoNi1VPQ")


# This is object detection for images, it should not be used with videos
im1 = cv2.imread("traffic.jpg")
results = model(source=im1)

#ONNX format is lighter and faster for edge devices
model.export(format="onnx")