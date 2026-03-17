import cv2
import argparse
import os
import time
import numpy as np
from flask import Flask, Response, render_template

app = Flask(__name__)

# used to record the time when we processed last from read video capture
prev_frame_time = 0

# used to record the time at which we processed current frame 
new_frame_time = 0

# font which we will be using to display FPS
font = cv2.FONT_HERSHEY_SIMPLEX

# time when we finish processing for this frame
# new_frame_time = time.time()

# Calculating the fps

# fps = 1/(new_frame_time-prev_frame_time)
# prev_frame_time = new_frame_time

# converting the fps into integer
# fps = int(fps)

# converting the fps to string so that we can display it on frame
# by using putText function
# fps = str(fps)

# fps = cap.get(cv2.CAP_PROP_FPS) # simple solution without calculation but it not accurate

def process_img(img):
  face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
  gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
  faces = face_cascade.detectMultiScale(gray, 1.1, 4)
  # count face
  face_count = len(faces)

  for (x, y, w, h) in faces:
    # specific location
    # blur function in openCV
    # img[y:y + h, x:x + w, :] = cv2.blur(img[y:y + h, x:x + w, :], (50, 50))
    
    # Blur with convolution
    laplacian_kernel = np.ones((20, 20))/400 # Increasing Kernel Size If you want a blur kernel that blurs more than an average blur
    img[y:y + h, x:x + w, :] = cv2.filter2D(img[y:y + h, x:x + w, :], -1, laplacian_kernel)
  
  return img, face_count

cap = cv2.VideoCapture(0)

def generate_frames():
  prev_time = time.time()
  fps = 0

  while True:
    ret, frame = cap.read()
    
    height, width, channels = frame.shape

    # Calculate FPS
    # (new_frame_time-prev_frame_time) s --> 1 frame
    # 1 s --> ?? frame
    current_time = time.time()
    fps = 1/(current_time-prev_time)
    prev_time = current_time

    fps = str(int(fps))

    frame, face_count= process_img(frame)
    # Our operations on the frame come here
    text_frame = frame
    text = f"{width}x{height} | fps:{fps} | Faces: {face_count}"
    cv2.putText(text_frame, text, (7, 70), font, 1, (100, 255, 0), 3, cv2.LINE_AA)

    # Encode frame as JPEG
    ret, buffer = cv2.imencode('.jpg', text_frame)
    frame = buffer.tobytes()
    
    # MJPEG streamq
    yield (b'--frame\r\n'
            b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
    

@app.route('/')
def index():
    return render_template('index.html')  # Simple HTML page

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
      
