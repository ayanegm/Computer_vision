# import face_recognition
# import cv2
# import numpy as np 
# import os
# from os import listdir
# from pathlib import Path
# from datetime import datetime
# import csv
# #this facerecoginition on live camera by cv2

# video_capture=cv2.VideoCapture(0) # get a refernce to the default webcam (0 for the default one)
# #it read image as pixels decode image into array of pixels)
# #it read images andturn it to numpy array in RGB order
# known_face_encodings=[]
# known_face_names=[]
# folder_dir="C:/projects/cv/photos"
# for image in os.listdir(folder_dir):
#     full_path = os.path.join(folder_dir, image)
#     known_face_encodings.append(face_recognition.face_encodings(face_recognition.load_image_file(full_path))[0])
#     known_face_names.append(Path(image).stem)

# #find faces in image array and covert each face into 128-number vecotr
# #it's list of numpy arrays , one foreach detected face
# # and we take only the first face of the list
# #attendance 
# attendance_file = "C:/projects/cv/attendance.csv"
# today_str = datetime.now().strftime("%Y-%m-%d")

# recorded_today = set()
# if os.path.exists(attendance_file):
#   with open(attendance_file, mode="r", newline="", encoding="utf-8") as f:
#     reader = csv.DictReader(f)
#     for row in reader:
#       if row.get("Date") == today_str and row.get("Name"):
#         recorded_today.add(row["Name"])
#  # start infinite loopto capture the frames till the break condition happens
# while True:
#     #read one frame from camera an return 2 values , ret (bool => return true if the frame was captured successfully )and frame it read images and return it to numpy array in BGR order

#     ret,frame= video_capture.read()
#     #convert the image from BGR color (whicch opencv uses) to rGB color(which face_recognition uses)
#     #so face_recogntiion read image channels as the order it expects
#     rgb_frame= cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

#  #scan rgb_frame and return list of bounding boxes forevery detected face
# #each box is a tuple ordered as (top,right,bottom,left)

#     face_locations=face_recognition.face_locations(rgb_frame)
#     # take the rgb image and turn it to 128 dimention encoding per face in the same exact order(that repersent the face feature)
#     face_encodings=face_recognition.face_encodings(rgb_frame,face_locations)
#     # zip pair the first boc withthe first encoding and thesecond boxwith the second encoding
#     #unpack the box into top,right,bottom,left and the encoding into varaibles
#     for(top,right,bottom,left),face_encoding in zip(face_locations,face_encodings):
#         # compare the live face against the known encoding 
#         #matches is list of boolean that contain true of false (accordingto the distance and threshold)
#         matches=face_recognition.compare_faces(known_face_encodings,face_encoding)
#         # if no face amtches
#         name="unknown"

#         # return numerical distance between face_encoding and each encoding in known_face_encodings list
#         #samller number means more similarity
#         #weget the pssible match
#         face_distances=face_recognition.face_distance(known_face_encodings,face_encoding)
#         # find the smallest value in face_distances list
#         best_match_index=np.argmin(face_distances)
#         # it check teh best match if true then it display theperson's name
#         if matches[best_match_index]:
#             name=known_face_names[best_match_index]
#         # record attendance
#         if name != "unknown" and name not in recorded_today:
#             current_date = datetime.now().strftime("%Y-%m-%d")
#             current_time = datetime.now().strftime("%H:%M:%S")
#         with open(attendance_file, mode="a", newline="", encoding="utf-8") as f:
#             writer = csv.writer(f)
#             writer.writerow([name, current_date, current_time])
#         recorded_today.add(name)
#         ##############
#         cv2.rectangle(frame,(left,bottom-35),(right,bottom),(0,0,255),2)
#         font=cv2.FONT_HERSHEY_DUPLEX
#         cv2.putText(frame,name,(left+6,bottom-6),font,1.0,(255,255,255),1)
#     cv2.imshow('Video',frame)

#     if cv2.waitKey(1) & 0xFF ==ord('q'):
#         break


# video_capture.release()
# cv2.destroyAllWindows()




import csv
from datetime import datetime
import os
from os import listdir
from pathlib import Path
import cv2
import face_recognition
import numpy as np

# this facerecoginition on live camera by cv2

video_capture = cv2.VideoCapture(
    0
)  # get a refernce to the default webcam (0 for the default one)
# it read image as pixels decode image into array of pixels)
# it read images andturn it to numpy array in RGB order
known_face_encodings = []
known_face_names = []
folder_dir = "C:/projects/cv/photos"
for image in os.listdir(folder_dir):
  full_path = os.path.join(folder_dir, image)
  known_face_encodings.append(
      face_recognition.face_encodings(face_recognition.load_image_file(full_path))[
          0
      ]
  )
  known_face_names.append(Path(image).stem)

# find faces in image array and covert each face into 128-number vecotr
# it's list of numpy arrays , one foreach detected face
# and we take only the first face of the list

# attendance part
attendance_file = "C:/projects/cv/attendance.csv"
today_str = datetime.now().strftime("%Y-%m-%d")

recorded_today = set()
if os.path.exists(attendance_file):
  with open(attendance_file, mode="r", newline="", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for row in reader:
      if row.get("Date") == today_str and row.get("Name"):
        recorded_today.add(row["Name"])
# attendance part

# start infinite loopto capture the frames till the break condition happens
while True:
  # read one frame from camera an return 2 values , ret (bool => return true if the frame was captured successfully )and frame it read images and return it to numpy array in BGR order

  ret, frame = video_capture.read()
  # convert the image from BGR color (whicch opencv uses) to rGB color(which face_recognition uses)
  # so face_recogntiion read image channels as the order it expects
  rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

  # scan rgb_frame and return list of bounding boxes forevery detected face
  # each box is a tuple ordered as (top,right,bottom,left)

  face_locations = face_recognition.face_locations(rgb_frame)
  # take the rgb image and turn it to 128 dimention encoding per face in the same exact order(that repersent the face feature)
  face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)
  # zip pair the first boc withthe first encoding and thesecond boxwith the second encoding
  # unpack the box into top,right,bottom,left and the encoding into varaibles
  for (top, right, bottom, left), face_encoding in zip(
      face_locations, face_encodings
  ):
    # compare the live face against the known encoding
    # matches is list of boolean that contain true of false (accordingto the distance and threshold)
    matches = face_recognition.compare_faces(
        known_face_encodings, face_encoding
    )
    # if no face amtches
    name = "unknown"

    # return numerical distance between face_encoding and each encoding in known_face_encodings list
    # samller number means more similarity
    # weget the pssible match
    face_distances = face_recognition.face_distance(
        known_face_encodings, face_encoding
    )
    # find the smallest value in face_distances list
    best_match_index = np.argmin(face_distances)
    # it check teh best match if true then it display theperson's name
    if matches[best_match_index]:
      name = known_face_names[best_match_index]

    # record attendance
    if name != "unknown" and name not in recorded_today:
      current_date = datetime.now().strftime("%Y-%m-%d")
      current_time = datetime.now().strftime("%H:%M:%S")
      with open(attendance_file, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([name, current_date, current_time])
      recorded_today.add(name)
          # record attendance

    ##############
    cv2.rectangle(frame, (left, bottom - 35), (right, bottom), (0, 0, 255), 2)
    font = cv2.FONT_HERSHEY_DUPLEX
    cv2.putText(
        frame, name, (left + 6, bottom - 6), font, 1.0, (255, 255, 255), 1
    )
  cv2.imshow("Video", frame)

  if cv2.waitKey(1) & 0xFF == ord("q"):
    break


video_capture.release()
cv2.destroyAllWindows()