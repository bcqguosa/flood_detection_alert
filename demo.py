#demo.py

import cv2
from picamera2 import Picamera2
from ultralytics import YOLO
from twilio.rest import Client
from datetime import datetime
import os, time , json
from dotenv import load_dotenv
load_dotenv(override = True)

from utils.func import sendGmail

picam2 = Picamera2()
picam2.preview_configuration.main.size = (1280, 720)
picam2.preview_configuration.main.format = "RGB888"
picam2.preview_configuration.align()
picam2.configure("preview")
picam2.start()

notification = True
start_time = datetime.now()

repeat = 0
pos = 0
cnt = 0 

model = YOLO("train/weights/best.pt")
client = Client(os.getenv("account_sid"), os.getenv("auth_token"))
time_gap_sec = (datetime.now() - start_time).seconds

while notification and repeat < 3:
    print(f"Start detection cycle {repeat+1}: \n")
    frame = picam2.capture_array()
    results = model(frame)
    annotated_frame = results[0].plot()

    time_gap_sec = (datetime.now() - start_time).seconds
    
    cnt += 1
    if results[0].probs.data[0].item() < results[0].probs.data[1].item():
        
        pos += 1        
        annotated_frame = cv2.copyMakeBorder(annotated_frame,10,10,10,10,cv2.BORDER_CONSTANT,value=[0,0,255])
        cv2.imshow("Camera", annotated_frame)
        
        #call = client.calls.create(
        #    to = "+12107484681",
        #    from_= "+12792064450",
        #    url = "https://e34aa3b48a90.ngrok-free.app/voice"
        #)        
        pos_ratio = pos / cnt if cnt > 0 else 0
        print(time_gap_sec, pos_ratio)

        if  (time_gap_sec > 15) and (pos_ratio > 0.8):
            #reset start time
            start_time = datetime.now()
            repeat += 1          

            # send email notice
            sendGmail(os.getenv("sender_email"), os.getenv("sender_password"), os.getenv("recipient_email"), 
                       "Flood Alert: Take Action Now !!!", f"This is a testing msg for flooding alert demo @ {str(datetime.now())} CDT.")

            # send message via Twilio with Acount SID and Auth Token from console.twilio.com
            # message = client.messages.create(
            #     to="+12109013668",
            #     from_="+12792064450",
            #     body=f'''Flood Alert: Take action now! \n This is NOT a real flooding alert tested @ {str(datetime.now())} CDT.''')
            call = client.calls.create(
                        to = "+12109013668",
                        #from_= "+12792064450",
                        from_= "+18554526673",
                        #url = "https://c0ea0b2737b2.ngrok-free.app/voice"
                        url = "https://f41c354a9657.ngrok-free.app/voice"
                        )            
            # stop detection after 2 positive notices
            if repeat == 2:
                notification = False

    else:
        cv2.imshow("Camera", annotated_frame)        
        
    if cv2.waitKey(1) == ord("q"):
        break
cv2.destroyAllWindows()
