import cv2
import argparse
import os
import time
import numpy as np


def cal_fps():
  pass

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
    laplacian_kernel = np.ones((25, 25))/625 # Increasing Kernel Size If you want a blur kernel that blurs more than an average blur
    img[y:y + h, x:x + w, :] = cv2.filter2D(img[y:y + h, x:x + w, :], -1, laplacian_kernel)
  
  return img, face_count

args = argparse.ArgumentParser()
args.add_argument("--mode", default='webcam-blur') # mode contain the mode selection of the user
args.add_argument("--filePath", default=None) # Path


args = args.parse_args()

output_dir = './output'
if not os.path.exists(output_dir): # first time will return False because in face detection folder don't have output folder
  os.makedirs(output_dir)

if args.mode in ["image"]:
    # read image
    # img_path = './data/testImg.jpg'# if image no face out.detection result is None

    img = cv2.imread(args.filePath)

    img = process_img(img)

    # save image
    cv2.imwrite(os.path.join(output_dir, 'output.png'), img)
  
elif args.mode in ['video']:

  cap = cv2.VideoCapture(args.filePath)
  ret, frame = cap.read()

  output_video = cv2.VideoWriter(os.path.join(output_dir, 'output.mp4'),
                                  cv2.VideoWriter_fourcc(*'MP4V'),
                                  25, # frame rate
                                  (frame.shape[1], frame.shape[0])) # width and height
                                
  while ret:
    frame = process_img(frame)
    output_video.write(frame)
    ret, frame = cap.read()
    
  cap.release()
  output_video.release()

elif args.mode in ['webcam-blur']:
  prev_time = time.time()
  fps = 0
  cap = cv2.VideoCapture(0)
  while True:
    ret, frame = cap.read()
    height, width, channels = frame.shape

    # font which we will be using to display FPS
    font = cv2.FONT_HERSHEY_SIMPLEX
    
    # Calculate FPS
    # (new_frame_time-prev_frame_time) s --> 1 frame
    # 1 s --> ?? frame
    current_time = time.time()
    fps = 1/(current_time-prev_time)
    prev_time = current_time
    # fps = cap.get(cv2.CAP_PROP_FPS) # simple solution without calculation but it not accurate
    fps = str(int(fps))
    frame, face_count= process_img(frame)
    # Our operations on the frame come here
    text_frame = frame
    text = f"{width}x{height} | fps:{fps} | Faces: {face_count}"
    cv2.putText(text_frame, text, (7, 70), font, 1, (100, 255, 0), 3, cv2.LINE_AA)

    cv2.imshow("frame", frame)
    if cv2.waitKey(40) & 0xFF == ord("q"): # once user presses the letter Q we are going to out the loop
      break
    
  cv2.destroyAllWindows()
  cap.release()
  
elif args.mode in ['webcam-bgsubtraction']:
  if args.algo == 'MOG2':
    backSub = cv2.createBackgroundSubtractorMOG2()
  else:
    backSub = cv2.createBackgroundSubtractorKNN()
  
  capture = cv2.VideoCapture(0)
  
  while True:
    ret, frame = capture.read()
    if frame is None:
        break
    fgMask = backSub.apply(frame)
    
    cv2.rectangle(frame, (10, 2), (100,20), (255,255,255), -1)
    cv2.putText(frame, str(capture.get(cv2.CAP_PROP_POS_FRAMES)), (15, 15),
              cv2.FONT_HERSHEY_SIMPLEX, 0.5 , (0,0,0))
    
    cv2.imshow('Frame', frame)
    cv2.imshow('FG Mask', fgMask)

    if cv2.waitKey(40) & 0xFF == ord("q"):
      break

  cv2.destroyAllWindows()
  cap.release()
  
      
