import os
import cv2 # if use lastest version cv2 will require numpy version >=2 and <2.3 but mediapipe require numpy version <2
import mediapipe as mp # can't use python > 3.10
import argparse
import time
import numpy as np

def process_img(img, face_detection):

  H, W , _ = img.shape
  # face detection using Mediapipe
  img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
  out = face_detection.process(img_rgb)
  if out.detections is not None:
    for detection in out.detections:
      location_data = detection.location_data
      bbox = location_data.relative_bounding_box
      
      x1, y1, w,h = bbox.xmin, bbox.ymin, bbox.width, bbox.height
      
      x = int(x1 * W) # x1 is %xmin of 100%W 
      y = int(y1 * H)
      w = int(w * W)
      h = int(h * H)
      
      # cv2.rectangle(img, (x1, y1), (x1 + w, y1 + h), (0, 255, 0), 5)
      # blur faces
      img[y:y + h, x:x + w, :] = cv2.blur(img[y:y + h, x:x + w, :], (50, 50)) # blur in face position and if assign position img will blur all
      return img

  # print(out.detections)
  # result :[label_id: 0
  # score: 0.970206618
  # location_data {
  #   format: RELATIVE_BOUNDING_BOX
  #   relative_bounding_box {
  #     xmin: 0.39051035 
  #     ymin: 0.225894138
  #     width: 0.225853652
  #     height: 0.186594591
  #   }
  #   relative_keypoints {
  #     x: 0.456786215
  #     y: 0.275243908
  #   }
  #   relative_keypoints {
  #     x: 0.557099879
  #     y: 0.277690411
  #   }
  #   relative_keypoints {
  #     x: 0.507918894
  #     y: 0.319909781
  #   }
  #   relative_keypoints {
  #     x: 0.506182969
  #     y: 0.356513232
  #   }
  #   relative_keypoints {
  #     x: 0.39520061
  #     y: 0.293058872
  #   }
  #   relative_keypoints {
  #     x: 0.606702447
  #     y: 0.297831059
  #   }
  # }
  # ]

  
# used to record the time when we processed last from read video capture
prev_frame_time = 0

# used to record the time at which we processed current frame 
new_frame_time = 0

def fps():
  # used to record the time when we processed last from read video capture
  prev_frame_time = 0

  # used to record the time at which we processed current frame 
  new_frame_time = 0

  return fps

args = argparse.ArgumentParser()

args.add_argument("--mode", default='webcam-blur') # mode contain the mode selection of the user
args.add_argument("--filePath", default=None) # Path
args.add_argument("--algo", default=None)

args = args.parse_args()

output_dir = './output'
if not os.path.exists(output_dir): # first time will return False because in face detection folder don't have output folder
  os.makedirs(output_dir)

# detect faces 
mp_face_detection = mp.solutions.face_detection

with mp_face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.5) as face_detection : # model_selection 0 = short-range(2 meter), 1 = full-range(5 meter)
  
  if args.mode in ["image"]:
    # read image
    # img_path = './data/testImg.jpg'# if image no face out.detection result is None

    img = cv2.imread(args.filePath)
    height, width, channels = img.shape
    img = process_img(img, face_detection)

    # save image
    cv2.imwrite(os.path.join(output_dir, 'output.png'), img)
  
  elif args.mode in ['video']:

    cap = cv2.VideoCapture(args.filePath)
    ret, frame = cap.read()
    height, width, channels = frame.shape
    output_video = cv2.VideoWriter(os.path.join(output_dir, 'output.mp4'),
                                   cv2.VideoWriter_fourcc(*'MP4V'),
                                   25, # frame rate
                                   (frame.shape[1], frame.shape[0])) # width and height
                                  

    
    while ret:
      frame = process_img(frame, face_detection)
      output_video.write(frame)
      ret, frame = cap.read()
      
    cap.release()
    output_video.release()
  
  elif args.mode in ['webcam-blur']:
    cap = cv2.VideoCapture(0)
    while True:
      ret, frame = cap.read()
      height, width, channels = frame.shape

      # font which we will be using to display FPS
      font = cv2.FONT_HERSHEY_SIMPLEX

      # time when we finish processing for this frame
      new_frame_time = time.time()

      # Calculating the fps
      # fps will be number of frame processed in given time frame
      # since their will be most of time error of 0.001 second
      # we will be subtracting it to get more accurate result
      fps = 1/(new_frame_time-prev_frame_time)
      prev_frame_time = new_frame_time

      # converting the fps into integer
      fps = int(fps)
      
      frame = process_img(frame, face_detection)
      # Our operations on the frame come here
      gray = frame
      text = f"{width}x{height} | fps:{fps}"
      cv2.putText(gray, text, (7, 70), font, 1, (100, 255, 0), 3, cv2.LINE_AA)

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
      
  elif args.mode in ['webcam-convolution']:
    capture = cv2.VideoCapture(0)
    
    while True:
      ret, frame = capture.read()
      if frame is None:
          break
      laplacian_kernel = np.array([[0, -1, 0],
                                [-1, 5, -1],
                                [0, -1, 0]])

      # ทำ convolution ด้วย filter2D
      sharpened = cv2.filter2D(frame, -1, laplacian_kernel)
      
      cv2.rectangle(frame, (10, 2), (100,20), (255,255,255), -1)
      cv2.putText(frame, str(capture.get(cv2.CAP_PROP_POS_FRAMES)), (15, 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5 , (0,0,0))
      
      cv2.imshow('Frame', frame)
      cv2.imshow('sharpened', sharpened)

      if cv2.waitKey(40) & 0xFF == ord("q"):
        break



  


