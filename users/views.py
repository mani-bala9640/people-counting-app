from ast import alias
from concurrent.futures import process
from django.shortcuts import render

# Create your views here.
from django.shortcuts import render, HttpResponse, redirect
from django.contrib import messages

import people_counter_django

from .models import UserRegistrationModel
from django.conf import settings
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.ticker as plticker
import datetime as dt
from sklearn import preprocessing, metrics
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn import metrics
from sklearn.metrics import classification_report
import re


# Create your views here.

def UserRegisterActions(request):
    if request.method == 'POST':

        name = request.POST.get('name')
        loginid = request.POST.get('loginid')
        password = request.POST.get('password')
        mobile = request.POST.get('mobile')
        email = request.POST.get('email')
        locality = request.POST.get('locality')
        address = request.POST.get('address')
        city = request.POST.get('city')
        state = request.POST.get('state')

        # -----------------------------
        # VALIDATIONS
        # -----------------------------

        # 1. Mobile validation (Indian)
        if not re.match(r'^[6-9][0-9]{9}$', mobile):
            messages.error(request, "Invalid mobile number. Must be 10 digits and start with 6-9.")
            return render(request, 'UserRegistrations.html')

        # 2. Password validation
        if not re.match(r'^(?=.*[A-Z])(?=.*\d)(?=.*[@$!%*?&]).{8,}$', password):
            messages.error(request, "Password must have 1 capital letter, 1 number, 1 special symbol, and be at least 8 characters long.")
            return render(request, 'UserRegistrations.html')

        # 3. Check duplicate login ID
        if UserRegistrationModel.objects.filter(loginid=loginid).exists():
            messages.error(request, "Login ID already taken. Try another.")
            return render(request, 'UserRegistrations.html')

        # 4. Check duplicate mobile
        if UserRegistrationModel.objects.filter(mobile=mobile).exists():
            messages.error(request, "Mobile number already registered.")
            return render(request, 'UserRegistrations.html')

        # 5. Check duplicate email
        if UserRegistrationModel.objects.filter(email=email).exists():
            messages.error(request, "Email already registered.")
            return render(request, 'UserRegistrations.html')

        # -----------------------------
        # SAVE DATA
        # -----------------------------
        UserRegistrationModel.objects.create(
            name=name,
            loginid=loginid,
            password=password,
            mobile=mobile,
            email=email,
            locality=locality,
            address=address,
            city=city,
            state=state,
            status='waiting'
        )

        messages.success(request, "Registration successful!")
        return render(request, 'UserRegistrations.html')

from django.shortcuts import redirect

def UserLoginCheck(request):
    if request.method == "POST":
        loginid = request.POST.get('loginid')
        pswd = request.POST.get('pswd')
        print("Login ID = ", loginid, ' Password = ', pswd)

        # Intercept admin credentials for unified login
        if loginid == 'admin' and pswd == 'admin':
            return redirect('AdminHome')

        try:
            check = UserRegistrationModel.objects.get(
                loginid=loginid, password=pswd)
            status = check.status
            print('Status is = ', status)
            if status == "activated":
                request.session['id'] = check.id
                request.session['loggeduser'] = check.name
                request.session['loginid'] = loginid
                request.session['email'] = check.email
                print("User id At", check.id, status)
                return redirect('UserHome')
            else:
                messages.error(request, 'Your Account is not yet activated by admin')
                return render(request, 'UserLogin.html')
        except Exception as e:
            print('Exception is ', str(e))
            pass
        messages.error(request, 'Invalid Login id and password')
    return render(request, 'UserLogin.html', {})



def UserHome(request):
    return render(request, 'users/UserHomePage.html', {})

from django.shortcuts import render
from django.http import HttpResponse


from django.core.files.storage import FileSystemStorage


import cv2
import numpy as np
from ultralytics import YOLO
from django.http import StreamingHttpResponse
from collections import deque
from deep_sort_realtime.deepsort_tracker import DeepSort
from .models import Session
import datetime

model = YOLO("yolov8n.pt")
line_y = 250
track_history = {}
total_in, total_out = 0, 0

from django.http import StreamingHttpResponse

import os
from django.conf import settings  # ← add this import

def live_stream_generator():
    model = YOLO("yolov8n.pt")
    tracker = DeepSort(max_age=40, n_init=3, max_cosine_distance=0.4)
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Always grab latest frame, no backlog

    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    start_time = datetime.datetime.now()
    session_filename = f"session_{start_time.strftime('%Y%m%d_%H%M%S')}.mp4"

    save_dir = os.path.join(settings.MEDIA_ROOT, 'videos')
    os.makedirs(save_dir, exist_ok=True)
    full_path = os.path.join(save_dir, session_filename)

    # Using 'avc1' (H.264) for maximum browser compatibility.
    # Fallback to 'XVID' or 'mp4v' if encoder is missing.
    try:
        fourcc = cv2.VideoWriter_fourcc(*'avc1')
        out = cv2.VideoWriter(full_path, fourcc, 20.0, (width, height))
        if not out.isOpened():
            raise Exception("avc1 failed")
    except:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v') # Universal fallback
        out = cv2.VideoWriter(full_path, fourcc, 20.0, (width, height))

    unique_ids = set()
    frame_count = 0
    SKIP = 3           # Run YOLO every 3rd frame — ~3x faster
    last_detections = []

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1

            # ── Only run YOLO on every SKIP-th frame ──
            if frame_count % SKIP == 0:
                inf_w = 640
                scale = inf_w / frame.shape[1] if frame.shape[1] > inf_w else 1.0
                if scale < 1.0:
                    inf_frame = cv2.resize(frame, (int(frame.shape[1]*scale), int(frame.shape[0]*scale)))
                else:
                    inf_frame = frame

                results = model(inf_frame, imgsz=480, conf=0.45, verbose=False)
                last_detections = []
                for box in results[0].boxes.data.cpu().numpy():
                    x1, y1, x2, y2, score, class_id = box
                    if int(class_id) == 0 and score > 0.45:
                        x1, x2 = x1/scale, x2/scale
                        y1, y2 = y1/scale, y2/scale
                        w, h = x2 - x1, y2 - y1
                        if w < 40 or h < 40:
                            continue
                        last_detections.append(([x1, y1, w, h], score, 'person'))

            tracks = tracker.update_tracks(last_detections, frame=frame)

            for track in tracks:
                if not track.is_confirmed():
                    continue
                track_id = track.track_id
                unique_ids.add(track_id)
                l, t, r, b = map(int, track.to_ltrb())
                cv2.rectangle(frame, (l, t), (r, b), (0, 255, 0), 2)
                cv2.putText(frame, f"ID {track_id}", (l, t - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            cv2.putText(frame, f"Total Count: {len(unique_ids)}", (30, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

            out.write(frame)

            current_time = datetime.datetime.now()
            if (current_time - start_time).total_seconds() >= 120:
                out.release()
                relative_path = f"videos/{session_filename}"
                Session.objects.create(
                    video=relative_path,
                    start_time=start_time,
                    end_time=current_time,
                    entered=0, exited=0,
                    inside=len(unique_ids)
                )
                start_time = current_time
                session_filename = f"session_{start_time.strftime('%Y%m%d_%H%M%S')}.mp4"
                full_path = os.path.join(save_dir, session_filename)
                try:
                    fourcc = cv2.VideoWriter_fourcc(*'avc1')
                    out = cv2.VideoWriter(full_path, fourcc, 20.0, (width, height))
                    if not out.isOpened():
                        raise Exception("avc1 failed")
                except:
                    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                    out = cv2.VideoWriter(full_path, fourcc, 20.0, (width, height))
                unique_ids = set()

            encode_params = [cv2.IMWRITE_JPEG_QUALITY, 75]
            _, jpeg = cv2.imencode('.jpg', frame, encode_params)
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + jpeg.tobytes() + b'\r\n')

    finally:
        end_time = datetime.datetime.now()
        cap.release()
        out.release()
        relative_path = f"videos/{session_filename}"
        Session.objects.create(
            video=relative_path,
            start_time=start_time,
            end_time=end_time,
            entered=0, exited=0,
            inside=len(unique_ids)
        )


def video_stream(request):
    return StreamingHttpResponse(
        live_stream_generator(),
        content_type='multipart/x-mixed-replace; boundary=frame'
    )

def live_page(request):
    return render(request, 'users/live.html')

from .models import Session

def sessions_list(request):
    search_date = request.GET.get('date', '')
    sessions = Session.objects.all()
    
    if search_date:
        sessions = sessions.filter(start_time__date=search_date)
        
    sessions = sessions.order_by('-start_time')
    return render(request, 'users/recorded_videos.html', {
        'sessions': sessions,
        'search_date': search_date
    })

from django.http import JsonResponse
from django.utils import timezone

def api_sessions(request):
    search_date = request.GET.get('date', '')
    sessions = Session.objects.all().order_by('-start_time')
    
    if search_date:
        sessions = sessions.filter(start_time__date=search_date)
        
    sessions = sessions[:50]
    data = []
    for s in sessions:
        local_start = timezone.localtime(s.start_time) if getattr(s, 'start_time', None) else None
        st_str = local_start.strftime("%d %b %Y, %I:%M %p") if local_start else "Unknown"
        video_url = f"/media/{s.video}" if s.video else ""
        data.append({
            'id': s.id,
            'start_time': st_str,
            'inside': s.inside,
            'video': video_url
        })
    return JsonResponse({'sessions': data})

def delete_session(request, session_id):
    if request.method == 'POST':
        try:
            session = Session.objects.get(id=session_id)
 
            # ── Delete the physical video file from disk ──
            if session.video:
                file_path = os.path.join(settings.MEDIA_ROOT, str(session.video))
                if os.path.exists(file_path):
                    os.remove(file_path)
 
            # ── Delete the DB record ──
            session.delete()
 
            return JsonResponse({'success': True})
 
        except Session.DoesNotExist:
            return JsonResponse({'success': False, 'error': 'Session not found'}, status=404)
        except Exception as e:
            return JsonResponse({'success': False, 'error': str(e)}, status=500)
 
    return JsonResponse({'success': False, 'error': 'Invalid method'}, status=405)

from django.core.files.storage import FileSystemStorage

def upload_media(request):
    if request.method == 'POST' and request.FILES.get('video_file'):
        video_file = request.FILES['video_file']
        fs = FileSystemStorage(location=os.path.join(settings.MEDIA_ROOT, 'uploads'))
        filename = fs.save(video_file.name, video_file)
        return render(request, 'users/stream_media.html', {'filename': filename})
    return render(request, 'users/upload_media.html')

def process_video_generator(filename):
    model = YOLO("yolov8n.pt")
    file_path = os.path.join(settings.MEDIA_ROOT, 'uploads', filename)
    
    ext = os.path.splitext(filename)[1].lower()
    is_image = ext in ['.jpg', '.jpeg', '.png', '.bmp', '.webp']

    start_time = datetime.datetime.now()
    total_count = 0

    if is_image:
        session_filename = f"media_{start_time.strftime('%Y%m%d_%H%M%S')}.jpg"
        save_dir = os.path.join(settings.MEDIA_ROOT, 'videos')
        os.makedirs(save_dir, exist_ok=True)
        full_path = os.path.join(save_dir, session_filename)

        frame = cv2.imread(file_path)
        if frame is not None:
            results = model(frame)
            boxes = results[0].boxes.data.cpu().numpy()

            for box in boxes:
                x1, y1, x2, y2, score, class_id = box
                if int(class_id) == 0 and score > 0.4:
                    total_count += 1
                    cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                    cv2.putText(frame, f"Person {total_count}", (int(x1), int(y1) - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            cv2.putText(frame, f"Total Count: {total_count}", (30, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

            cv2.imwrite(full_path, frame)

            _, jpeg = cv2.imencode('.jpg', frame)
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + jpeg.tobytes() + b'\r\n')

        end_time = datetime.datetime.now()
        if os.path.exists(file_path):
            try:
                os.remove(file_path)
            except Exception as e:
                print(f"Could not remove {file_path}: {e}")

        relative_path = f"videos/{session_filename}"
        Session.objects.create(
            video=relative_path,
            start_time=start_time,
            end_time=end_time,
            entered=0,
            exited=0,
            inside=total_count
        )
        return

    # --- VIDEO PROCESSING ---
    tracker = DeepSort(max_age=40, n_init=3, max_cosine_distance=0.4)
    cap = cv2.VideoCapture(file_path)

    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps == 0 or np.isnan(fps):
        fps = 20.0

    session_filename = f"media_{start_time.strftime('%Y%m%d_%H%M%S')}.mp4"
    save_dir = os.path.join(settings.MEDIA_ROOT, 'videos')
    os.makedirs(save_dir, exist_ok=True)
    full_path = os.path.join(save_dir, session_filename)

    try:
        fourcc = cv2.VideoWriter_fourcc(*'avc1')
        out = cv2.VideoWriter(full_path, fourcc, fps, (width, height))
        if not out.isOpened():
            raise Exception("avc1 failed")
    except:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(full_path, fourcc, fps, (width, height))

    unique_ids = set()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            results    = model(frame)
            detections = []
            boxes      = results[0].boxes.data.cpu().numpy()

            for box in boxes:
                x1, y1, x2, y2, score, class_id = box
                if int(class_id) == 0 and score > 0.4:
                    w = x2 - x1
                    h = y2 - y1
                    if w < 40 or h < 40:
                        continue
                    detections.append(([x1, y1, w, h], score, 'person'))

            tracks = tracker.update_tracks(detections, frame=frame)

            for track in tracks:
                if not track.is_confirmed():
                    continue
                track_id = track.track_id
                unique_ids.add(track_id)
                
                l, t, r, b = map(int, track.to_ltrb())
                cv2.rectangle(frame, (l, t), (r, b), (0, 255, 0), 2)
                cv2.putText(frame, f"ID {track_id}", (l, t - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            cv2.putText(frame, f"Total Count: {len(unique_ids)}", (30, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

            out.write(frame)

            _, jpeg = cv2.imencode('.jpg', frame)
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + jpeg.tobytes() + b'\r\n')

    finally:
        end_time = datetime.datetime.now()
        cap.release()
        out.release()
        
        # Cleanup uploaded file
        if os.path.exists(file_path):
            try:
                os.remove(file_path)
            except Exception as e:
                print(f"Could not remove {file_path}: {e}")

        relative_path = f"videos/{session_filename}"
        Session.objects.create(
            video=relative_path,
            start_time=start_time,
            end_time=end_time,
            entered=0,
            exited=0,
            inside=len(unique_ids)
        )

def process_media(request, filename):
    return StreamingHttpResponse(
        process_video_generator(filename),
        content_type='multipart/x-mixed-replace; boundary=frame'
    )
