# Use OpenCV for accessing cameras
import cv2
import os
import datetime

# initialize the two cameras
cam_left  = cv2.VideoCapture(0)
cam_right = cv2.VideoCapture(1)

# Initialize output path and folder from current date and time
current_now = datetime.now()
current_now_formatted = current_now.strftime("%Y-%m-%d_%H:%M:%S")
output_path = f"/home/Desktop/THIMBLE_Vision/labeled/{current_now_formatted}/"
os.mkdir(output_path, exist_ok=True)

assert cam_left.isOpened(), "Camera_Left is not able to be accessed."
assert cam_right.isOpened(), "Camera_Right is not able to be accessed."

# Get camera photo
ret_left, frame_left   = cam_left.read()
ret_right, frame_right = cam_right.read()

# Write photo to output folder
if ret_left and ret_right:
	cv2.imwrite(f"{output_path}/image_left.png", frame_left)
	cv2.imwrite(f"{output_path}/image_right.png", frame_right)
	print(f"image pair successfully saved to {output_path}")
else:
	print(f"image capture failed. Left capture is {ret_left} and right capture is {ret_right}")
