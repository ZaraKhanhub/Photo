import cv2
import numpy as np
import time
import mediapipe as mp
mp_hands=mp.solutions.hands
hands=mp_hands.Hands(min_detection_confidence=0.7,min_tracking_confidence=0.8)
mp_drawing=mp.solutions.drawing_utils
filter=(None,"grayscale","sepia","negative","blur")
current_filter=0
cap=cv2.VideoCapture(0)
if not cap.isOpened():
    print("Sorry! Failed to open webcam")
    exit()
lat=0
dt=1
def apply_filters(frame,filtertype):
    if filter=="grayscale":
        return cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    elif filtertype=="sepia":
        sepiafilter=np.array([[0.272,0.534,0.131],[0.349,0.686,0.168],[0.393,0.769,0.189]])
        sepiaframe=cv2.transform(frame,sepiafilter)
        sepiaframe=np.clip(sepiaframe,0,255)
        return sepiaframe.astype(np.uint8)
    elif filtertype=="negative":
        return cv2.bitwise_not(frame)
    elif filtertype=="blur":
        return cv2.GaussianBlur(frame,(15,15),0)
    return frame
while True:
    ret,frame=cap.read()
    if not ret:
        print("Failed to read frame")
        break
    image=cv2.flip(frame,1)
    image_RGB=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
    result=hands.process(image_RGB)
    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            mp_drawing.draw_landmarks(image,hand_landmarks,mp_hands.HAND_CONNECTIONS)
            thumb_tip=hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_TIP]
            index_tip=hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
            ring_tip=hand_landmarks.landmark[mp_hands.HandLandmark.RING_FINGER_TIP]
            middle_tip=hand_landmarks.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_TIP]
            pinky_tip=hand_landmarks.landmark[mp_hands.HandLandmark.PINKY_TIP]
            FH,FW,C=image.shape
            thumb_x=int(thumb_tip.x*FW)
            thumb_y=int(thumb_tip.y*FH)
            index_x=int(index_tip.x*FW)
            index_y=int(index_tip.y*FH)
            ring_x=int(ring_tip.x*FW)
            ring_y=int(ring_tip.y*FH)
            middle_x=int(middle_tip.x*FW)
            middle_y=int(middle_tip.y*FH)
            pinky_x=int(pinky_tip.x*FW)
            pinky_y=int(pinky_tip.y*FH)
            cv2.circle(image,(thumb_x,thumb_y),10,(0,255,0),cv2.FILLED)
            cv2.circle(image,(index_x,index_y),10,(0,0,255),cv2.FILLED)
            cv2.circle(image,(ring_x,ring_y),10,(255,0,0),cv2.FILLED)
            cv2.circle(image,(middle_x,middle_y),10,(126,0,122),cv2.FILLED)
            cv2.circle(image,(pinky_x,pinky_y),10,(0,25,45),cv2.FILLED)
            current_time=time.time()
            if abs(thumb_x-index_x)<30 and abs(thumb_y-index_y)<30:
                if (current_time-lat)>dt:
                    cv2.putText(image,"Picture Capture",(50,50),cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,255),2)
                    lat=current_time
                    cv2.imwrite(f"picture_{int(time.time())}.jpg",image)
                    print("Picture saved")
            elif(abs(thumb_x-middle_x)<30 and abs(thumb_y-middle_y)<30) or (abs(thumb_x-ring_x)<30 and abs(thumb_y-ring_y)<30) or (abs(thumb_x-pinky_x)<30 and abs(thumb_y-pinky_y)<30):
                if (current_time-lat)>dt:
                    current_filter=(current_filter+1)%len(filter)
                    lat=current_time
                    print("Switch the filter")
    filterimage=apply_filters(image,filter[current_filter])
    if filter[current_filter]=="grayscale":
        cv2.imshow("GSP app",cv2.cvtColor(filterimage,cv2.COLOR_GRAY2BGR))
    else:
        cv2.imshow("GSP app",filterimage)
    if cv2.waitKey(1)& 0xFF==ord("q"):
        break
cap.release()
cv2.destroyAllWindows()
                    