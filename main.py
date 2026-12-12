import cv2 as cv
import os
from datetime import datetime
import face_recognition
import numpy as np
import csv
video_capture = cv.VideoCapture(0) # 0 beacuse we will take video from default webcam 
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PHOTOS_DIR = os.path.join(BASE_DIR, "photos")

elon_image = face_recognition.load_image_file(os.path.join(PHOTOS_DIR, "elon.jpg"))
elon_encoding = face_recognition.face_encodings(elon_image)[0]

mo_image = face_recognition.load_image_file(os.path.join(PHOTOS_DIR, "mo.jpg"))
mo_encoding = face_recognition.face_encodings(mo_image)[0]

zaha_image = face_recognition.load_image_file(os.path.join(PHOTOS_DIR, "zaha.jpg"))
zaha_encoding = face_recognition.face_encodings(zaha_image)[0]

mark_image = face_recognition.load_image_file(os.path.join(PHOTOS_DIR, "mark.png"))
mark_encoding = face_recognition.face_encodings(mark_image)[0]
known_face_encodings=[elon_encoding,mo_encoding,zaha_encoding,mark_encoding] # list of known face encodings
known_face_names=["Elon Musk","Mo Salah","Zaha Hadid","Mark Zakerburg"] # list of known face names

students=known_face_names.copy() # copy the known face names to students list

face_locations=[] # list to store the face locations

face_encodings=[] # list to store the face encodings(raw data)
face_names=[] # list to store the face names
s=True # variable to control the while loop

now=datetime.now() # get the current date and time
current_date=now.strftime("%Y-%m-%d") # format the current date

f=open(f"{current_date}.csv","w+") # create a csv file with the current date
lnwritter=csv.writer(f) # create a csv writer object

while True:
    _, frame = video_capture.read()
    small_frame = cv.resize(frame, (0, 0), fx=0.25, fy=0.25)
    rgb_small_frame = cv.cvtColor(small_frame, cv.COLOR_BGR2RGB)

    if s:
        face_locations=face_recognition.face_locations(rgb_small_frame) # get the face locations in the frame
        face_encodings=face_recognition.face_encodings(rgb_small_frame,face_locations) # get the face encodings in the frame

        face_names=[]
        for face_encoding in face_encodings:
            matches=face_recognition.compare_faces(known_face_encodings,face_encoding) # compare the face encodings with known face encodings
            name=""

            face_distance=face_recognition.face_distance(known_face_encodings,face_encoding) # get the distance between the known face encodings and the current face encoding
            best_match_index=np.argmin(face_distance) # get the index of the best match

            if matches[best_match_index]: # if there is a match
                name=known_face_names[best_match_index] # get the name of the matched person

            face_names.append(name) # append the name to the face names list

            if name in known_face_names: # if the name is in the known face names list
                if name in students: # if the name is in the students list
                    students.remove(name) # remove the name from the students list
                    print(students)
                    current_time=now.strftime("%H-%M-%S") # get the current time
                    lnwritter.writerow([name,current_time]) # write the name and time to the csv file

    cv.imshow("Attendance System",frame) # show the frame in a window

    if cv.waitKey(1) & 0xFF==ord("q"): # if 'q' is pressed, break the loop
        break
video_capture.release() # release the video capture
cv.destroyAllWindows() # destroy all the windows
f.close() # close the csv file