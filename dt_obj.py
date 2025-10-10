#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Full script: homing STEP1 -> homing STEP2+STEP3 to IDLE -> vision capture/process ->
for each detected object sequentially move: ID1 -> STEP3 (t1_adj), ID2 -> STEP2 (t2_adj), ID3 -> servo pin 12 (t3_adj).

Đã cập nhật:
 - process_image_get_objects trả thêm "orientation_deg" và "theta4_deg" cho từng object,
   meta chứa "ruler_angle_deg".
 - Phần di chuyển STEP2, STEP3 và servo khi pick/place chạy đồng thời bằng threading.
 - Homing vẫn chạy tuần tự (không dùng thread).
"""

import RPi.GPIO as GPIO
import time
import threading
import subprocess
import cv2
import numpy as np
import math
import board
import busio
from adafruit_pca9685 import PCA9685
from PIL import Image
from luma.core.interface.serial import spi
from luma.lcd.device import ili9341

GPIO.setmode(GPIO.BCM)
GPIO.setwarnings(False)

# ------------------------------------------------------------------
# CONFIG (tùy chỉnh nếu cần)
# ------------------------------------------------------------------
PULSE_DELAY = 0.002
# NOTE: these two are PCA9685 channels (0..15) used for servos
SERVO_CHANNELS = [0, 1]    # channel 0 = gripper rotation, channel1 = gripper open/close
SERVO_FREQ = 50
STEP2_STEP_PER_DEG = 4.0    # bước/độ cho STEP2
STEP3_STEP_PER_DEG = 2.5    # bước/độ cho STEP3
STEP1_STEP_PER_CM = 200     # bước/cm cho STEP1 homing->up
STEP2_LIMIT_ANGLE = 235.0
STEP3_LIMIT_ANGLE = 202.0

# Vision config
L1 = 9
L2 = 10.5
L3 = 6
THETA4 = 120.0
AREA_THR = 2000
LOW_CONTRAST = 30
RED_MIN_AREA = 100
CHOOSE_THRESH_DEG = 10.0
ORIGIN_BOX_SIDE = 500
step2_step3_homed = None
# I2C init + PCA9685
i2c = busio.I2C(board.SCL, board.SDA)
pca = PCA9685(i2c)
pca.frequency = SERVO_FREQ   # 50Hz cho servo

# lock để bảo vệ i2c khi dùng multithread
i2c_lock = threading.Lock()

# ------------------------------------------------------------------
# TFT init
# ------------------------------------------------------------------
serial = spi(port=0, device=0, gpio_DC=24, gpio_RST=25, gpio_CS=8)
device = ili9341(serial, width=320, height=240, rotate=0)

# ------------------------------------------------------------------
# Helpers for servo PCA9685
# ------------------------------------------------------------------
def angle_to_pwm(angle, min_us=500, max_us=2500, freq=SERVO_FREQ):
    # chuyển đổi góc (0–180) -> giá trị 16-bit cho PCA9685
    pulse_range = max_us - min_us
    us = min_us + (angle / 180.0) * pulse_range
    period_us = 1000000.0 / freq
    value = int((us / period_us) * 65535)
    return max(0, min(65535, value))

def set_servo_angle(channel, angle):
    """Set servo position via PCA9685 in a thread-safe way."""
    a = max(0.0, min(180.0, float(angle)))
    pwm_val = angle_to_pwm(a)
    with i2c_lock:
        pca.channels[channel].duty_cycle = pwm_val
    # small delay for servo to start moving; adjust if needed
    time.sleep(0.05)
    print(f"[PCA9685 SERVO CH{channel}] set to {a}° (duty={pwm_val})")

def sweep_servo_angle(channel, start_angle, end_angle, step=10, delay=0.2):
    """
    Quét servo từ start_angle -> end_angle (hoặc ngược lại) dùng PCA9685.
    """
    if start_angle < end_angle:
        rng = range(int(start_angle), int(end_angle)+1, step)
    else:
        rng = range(int(start_angle), int(end_angle)-1, -step)

    for angle in rng:
        set_servo_angle(channel, angle)
        time.sleep(delay)

# ------------------------------------------------------------------
# GPIO / motor setup & helpers
# ------------------------------------------------------------------
def pulse_step(step_pin, delay=PULSE_DELAY):
    GPIO.output(step_pin, GPIO.HIGH)
    time.sleep(delay)
    GPIO.output(step_pin, GPIO.LOW)
    time.sleep(delay)

def step_n_steps(motor, steps, delay=PULSE_DELAY, direction=GPIO.LOW):
    GPIO.output(motor["DIR"], direction)
    for _ in range(steps):
        pulse_step(motor["STEP"], delay)

# STEP1
STEPPER1 = {"NAME": "STEP1", "STEP": 17, "DIR": 27, "LIMIT": 19}
GPIO.setup(STEPPER1["STEP"], GPIO.OUT)
GPIO.output(STEPPER1["STEP"], GPIO.LOW)
GPIO.setup(STEPPER1["DIR"], GPIO.OUT)
GPIO.setup(STEPPER1["LIMIT"], GPIO.IN, pull_up_down=GPIO.PUD_UP)

def stepper1_home_and_up(distance_cm=5, step_per_cm=STEP1_STEP_PER_CM):
    motor = STEPPER1
    GPIO.output(motor["DIR"], GPIO.HIGH)  # HIGH = xuống
    print(f"[{motor['NAME']}] Đang quay xuống về LIMIT...")
    count = 0
    timeout = time.time() + 8.0
    while True:
        if GPIO.input(motor["LIMIT"]) == 0:
            print(f"[{motor['NAME']}] LIMIT chạm sau {count} bước (mốc 0 cm).")
            break
        pulse_step(motor["STEP"], PULSE_DELAY)
        count += 1
        if time.time() > timeout:
            raise RuntimeError(f"{motor['NAME']} homing timeout")
    # Quay lên distance_cm
    steps_up = int(distance_cm * step_per_cm)
    print(f"[{motor['NAME']}] Quay lên {distance_cm} cm = {steps_up} bước.")
    GPIO.output(motor["DIR"], GPIO.LOW)
    step_n_steps(motor, steps_up, PULSE_DELAY, GPIO.LOW)
    print(f"[{motor['NAME']}] Đã di chuyển lên {distance_cm} cm.")

# STEP2 & STEP3
STEPPER2 = {"NAME": "STEP2", "STEP": 22, "DIR": 23, "LIMIT": 16, "angle": None}
STEPPER3 = {"NAME": "STEP3", "STEP": 20, "DIR": 21, "LIMIT": 26, "angle": None}
for m in (STEPPER2, STEPPER3):
    GPIO.setup(m["STEP"], GPIO.OUT)
    GPIO.output(m["STEP"], GPIO.LOW)
    GPIO.setup(m["DIR"], GPIO.OUT)
    GPIO.setup(m["LIMIT"], GPIO.IN, pull_up_down=GPIO.PUD_UP)

def move_to_angle_after_homing(motor, target_angle, step_per_deg, limit_angle, dir_to_limit=GPIO.LOW):
    """
    Homing -> motor hits limit, sau đó quay reverse về target_angle.
    Cập nhật motor['angle'] = target_angle.
    """
    print(f"[{motor['NAME']}] Đang đi tới limit (homing)...")
    GPIO.output(motor["DIR"], dir_to_limit)
    count = 0
    timeout = time.time() + 8.0
    while True:
        if GPIO.input(motor["LIMIT"]) == 0:
            print(f"[{motor['NAME']}] LIMIT chạm sau {count} bước (≈ {limit_angle}°).")
            break
        pulse_step(motor["STEP"], PULSE_DELAY)
        count += 1
        if time.time() > timeout:
            raise RuntimeError(f"{motor['NAME']} homing timeout")
    # Tính bước cần reverse
    diff_angle = abs(limit_angle - target_angle)
    steps = int(diff_angle * step_per_deg)
    reverse_dir = GPIO.HIGH if dir_to_limit == GPIO.LOW else GPIO.LOW
    print(f"[{motor['NAME']}] Từ {limit_angle}° → {target_angle}°: {steps} bước reverse.")
    step_n_steps(motor, steps, PULSE_DELAY, reverse_dir)
    motor["angle"] = float(target_angle)
    print(f"[{motor['NAME']}] Đã tới góc {target_angle}°. angle stored = {motor['angle']}°")

def move_motor_to_target(motor, target_angle, step_per_deg):
    """
    Di chuyển motor từ motor['angle'] -> target_angle.
    Quy tắc:
      - STEP3: giữ nguyên (target > current => HIGH, target < current => LOW)
      - STEP2: đảo ngược (HIGH -> LOW, target > current => LOW)
    """
    if motor.get("angle") is None:
        raise RuntimeError(f"{motor['NAME']} chưa có angle. Chạy homing trước.")

    current = float(motor["angle"])
    if abs(target_angle - current) < 1e-6:
        print(f"[{motor['NAME']}] target == current ({current}°) -> skip.")
        return

    diff_deg = abs(target_angle - current)
    steps = int(diff_deg * step_per_deg)

    direction = GPIO.HIGH if target_angle > current else GPIO.LOW

    # Nếu motor là STEP2 thì đảo chiều
    if motor["NAME"] == "STEP2":
        direction = GPIO.LOW if direction == GPIO.HIGH else GPIO.HIGH

    print(
        f"[{motor['NAME']}] Di chuyển {current}° -> {target_angle}° "
        f"({diff_deg}° = {steps} bước). "
        f"Direction={'HIGH' if direction==GPIO.HIGH else 'LOW'}"
    )

    step_n_steps(motor, steps, PULSE_DELAY, direction)
    motor["angle"] = float(target_angle)
    print(f"[{motor['NAME']}] Đã cập nhật angle = {motor['angle']}°")

# ------------------------------------------------------------------
# Vision helpers
# ------------------------------------------------------------------
def white_balance(img):
    b, g, r = cv2.split(img)
    avg_b, avg_g, avg_r = np.mean(b), np.mean(g), np.mean(r)
    avg_b = avg_b if avg_b != 0 else 1.0
    avg_g = avg_g if avg_g != 0 else 1.0
    avg_r = avg_r if avg_r != 0 else 1.0
    avg_gray = (avg_b + avg_g + avg_r) / 3.0
    kb, kg, kr = avg_gray / avg_b, avg_gray / avg_g, avg_gray / avg_r
    b = cv2.multiply(b, kb)
    g = cv2.multiply(g, kg)
    r = cv2.multiply(r, kr)
    balanced = cv2.merge([b, g, r])
    return np.clip(balanced, 0, 255).astype(np.uint8)

def convert_low_contrast_pixels_to_white(img, threshold=30):
    min_val = np.min(img, axis=2)
    max_val = np.max(img, axis=2)
    low_contrast_mask = (max_val - min_val) < threshold
    img[low_contrast_mask] = [255, 255, 255]
    return img

def detect_color_name(r, g, b):
    color_list = {
        "RED": (255, 0, 0),
        "GREEN": (0, 255, 0),
        "BLUE": (0, 0, 255),
    }
    distance = {c: math.hypot(r-mr, g-mg, b-mb) for c,(mr,mg,mb) in color_list.items()}
    return min(distance.items(), key=lambda x: x[1])[0]

def find_largest_red_contour(img_bgr, min_area=100):
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    lower1 = np.array([0, 80, 40]); upper1 = np.array([10, 255, 255])
    lower2 = np.array([160, 80, 40]); upper2 = np.array([180, 255, 255])
    mask1 = cv2.inRange(hsv, lower1, upper1)
    mask2 = cv2.inRange(hsv, lower2, upper2)
    mask = cv2.bitwise_or(mask1, mask2)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5,5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, mask
    contours = sorted(contours, key=lambda c: cv2.contourArea(c), reverse=True)
    if cv2.contourArea(contours[0]) < min_area:
        return None, mask
    return contours[0], mask

def _rect_long_edge_angle_deg(rect):
    """Return orientation of the long edge in degrees, math conv (+X right, +Y up), range [-90,90)."""
    box = cv2.boxPoints(rect)
    pts = np.intp(box)
    longest_len = 0.0
    longest_vec = (0.0, 0.0)
    for i in range(4):
        x1,y1 = pts[i]
        x2,y2 = pts[(i+1)%4]
        dx = x2 - x1; dy = y2 - y1
        L = math.hypot(dx, dy)
        if L > longest_len:
            longest_len = L
            longest_vec = (dx, dy)
    if longest_len < 1e-6:
        return 0.0
    dx, dy = longest_vec
    ang_rad = math.atan2(-dy, dx)
    ang_deg = math.degrees(ang_rad)
    ang180 = (ang_deg + 180.0) % 180.0
    if ang180 >= 90.0:
        ang180 -= 180.0
    if ang180 < -90.0:
        ang180 += 180.0
    return float(ang180)

def detect_ruler_angle_from_edges(edges_img, min_line_len=80, max_gap=10, threshold=60):
    lines = cv2.HoughLinesP(edges_img, 1, np.pi/180, threshold=threshold, minLineLength=min_line_len, maxLineGap=max_gap)
    if lines is None:
        return None
    angles = []
    for l in lines.reshape(-1,4):
        x1,y1,x2,y2 = l
        dx = x2 - x1; dy = y2 - y1
        ang_rad = math.atan2(-dy, dx)
        ang_deg = math.degrees(ang_rad)
        ang180 = (ang_deg + 180.0) % 180.0
        if ang180 >= 90.0:
            ang180 -= 180.0
        if ang180 < -90.0:
            ang180 += 180.0
        angles.append(ang180)
    if len(angles) == 0:
        return None
    arr = np.array(angles)
    bins = {}
    for a in arr:
        k = int(round(a))
        bins.setdefault(k, []).append(a)
    best = max(bins.keys(), key=lambda k: len(bins[k]))
    return float(np.median(bins[best]))

def _angle_to_0_360_from_minus90_90(a):
    if a < 0:
        return a + 360.0
    return a

def process_image_get_objects(input_path,
                              area_threshold=2000,
                              low_contrast_thr=30,
                              red_min_area=100,
                              real_side_cm=2.0,
                              origin_box_side=500):
    """
    Trả về: results, meta, output_annotated_img
    Each object dict includes:
      - orientation_deg  ([-90,90) math conv, long-edge)
      - theta4_deg       (mapped to [0,360) used as theta4)
    meta includes:
      - ruler_angle_deg  ([-90,90) math conv)
    """
    img = cv2.imread(input_path)
    if img is None:
        return None, {"error": f"Không đọc được ảnh: {input_path}"}, None

    balanced = white_balance(img)
    processed_image = convert_low_contrast_pixels_to_white(balanced.copy(), threshold=low_contrast_thr)

    gray = cv2.cvtColor(processed_image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5,5), 0)
    thresh_val, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5,5))
    opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
    closing = cv2.morphologyEx(opening, cv2.MORPH_CLOSE, kernel)
    edges = cv2.Canny(closing, 50, 150)

    contours_all, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    h, w = img.shape[:2]
    side = int(min(origin_box_side, w, h))
    x_center = w // 2
    x0 = max(0, x_center - side // 2)
    x1 = min(w, x0 + side)
    y0 = 0
    y1 = min(h, side)

    roi = balanced[y0:y1, x0:x1]
    red_contour, red_mask = find_largest_red_contour(roi, min_area=red_min_area)

    output = balanced.copy()
    overlay = output.copy()
    cv2.rectangle(overlay, (x0, y0), (x1, y1), (255, 0, 0), -1)
    cv2.addWeighted(overlay, 0.08, output, 0.92, 0, output)
    cv2.rectangle(output, (x0, y0), (x1, y1), (255, 0, 0), 2)
    cv2.putText(output, f"Origin ROI {side}x{side}px (Top-Center)", (x0+6, y1-8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,0,0), 1)

    if red_contour is None:
        cv2.putText(output, "ERROR: Origin (RED) NOT FOUND in ROI", (x0+6, y0+22), cv2.FONT_HERSHEY_SIMPLEX, 2, (0,0,255), 2)
        ruler_guess = detect_ruler_angle_from_edges(edges)
        meta_err = {"error": "Không tìm thấy vật đỏ tham chiếu (red) TRONG ROI.", "origin_roi": (int(x0), int(y0), int(x1), int(y1)), "origin_found_in_roi": False}
        meta_err["ruler_angle_deg"] = ruler_guess
        return None, meta_err, output

    rect_red = cv2.minAreaRect(red_contour)
    (rx, ry), (rwidth, rheight), rangle = rect_red
    side_pixels = (rwidth + rheight) / 2.0
    if side_pixels <= 0:
        cv2.putText(output, "ERROR: Invalid red side size", (x0+6, y0+22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)
        return None, {"error": "Kích thước cạnh tính được <=0 từ vật đỏ tham chiếu."}, output
    pixel_to_cm = real_side_cm / side_pixels

    Mr = cv2.moments(red_contour)
    if Mr.get("m00", 0) == 0:
        cv2.putText(output, "ERROR: Cannot compute red centroid", (x0+6, y0+22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)
        return None, {"error": "Không tính được centroid cho vật đỏ."}, output

    red_cx = int(Mr["m10"] / Mr["m00"]) + x0
    red_cy = int(Mr["m01"] / Mr["m00"]) + y0

    origin_offset_px = (0, -2)
    origin_x = red_cx + origin_offset_px[0]
    origin_y = red_cy + origin_offset_px[1]

    ruler_angle = detect_ruler_angle_from_edges(edges)
    if ruler_angle is None:
        ruler_angle = _rect_long_edge_angle_deg(rect_red)

    r_ang_rad = math.radians(ruler_angle)
    line_len = max(w, h) * 1.2
    dx = math.cos(r_ang_rad) * line_len
    dy = -math.sin(r_ang_rad) * line_len
    x_start = int(red_cx - dx/2); y_start = int(red_cy - dy/2)
    x_end = int(red_cx + dx/2); y_end = int(red_cy + dy/2)
    cv2.line(output, (x_start, y_start), (x_end, y_end), (0,0,200), 2)
    cv2.putText(output, f"ruler={ruler_angle:+.1f}deg", (red_cx+8, red_cy+24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,200), 2)

    results = []
    object_id = 0

    for contour in contours_all:
        area = cv2.contourArea(contour)
        if area < area_threshold:
            continue
        M = cv2.moments(contour)
        if M.get("m00", 0) == 0:
            continue
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])

        # skip red marker
        if abs(cx - red_cx) <= 2 and abs(cy - red_cy) <= 2:
            continue

        object_id += 1
        dx_px = cx - origin_x
        dy_px = cy - origin_y
        dx_cm = dx_px * pixel_to_cm
        dy_cm = dy_px * pixel_to_cm

        mask_local = np.zeros(gray.shape, np.uint8)
        cv2.drawContours(mask_local, [contour], -1, 255, -1)
        mean_val = cv2.mean(img, mask=mask_local)
        b, g, r = int(mean_val[0]), int(mean_val[1]), int(mean_val[2])
        color_name = detect_color_name(r, g, b)

        rect = cv2.minAreaRect(contour)
        box = cv2.boxPoints(rect); box = np.intp(box)
        cv2.drawContours(output, [box], -1, (0,255,0), 2)
        cv2.circle(output, (cx, cy), 4, (255,0,0), -1)
        cv2.line(output, (cx, cy), (red_cx, red_cy), (255,255,0), 1)

        obj_orient_deg = _rect_long_edge_angle_deg(rect)
        theta4_obj = _angle_to_0_360_from_minus90_90(obj_orient_deg)

        cv2.putText(output, f"ori={obj_orient_deg:+.1f}deg theta4={theta4_obj:.1f}", (cx+8, cy+42), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,200,200), 2)

        cv2.putText(output, f"ID:{object_id}", (cx-40, cy-80),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 1)
        cv2.putText(output, f"{color_name}", (cx-40, cy-44),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255), 1)
        cv2.putText(output, f"({dx_px:+d}px,{dy_px:+d}px)", (cx+8, cy-6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 1)
        cv2.putText(output, f"({dx_cm:+.3f}cm,{dy_cm:+.3f}cm)", (cx+8, cy+20),
                    cv2.FONT_HERSHEY_SIMPLEX,0.8 , (0,255,255), 1)

        results.append({
            "id": object_id,
            "cx": cx,
            "cy": cy,
            "area": area,
            "color": color_name,
            "dx_px_to_origin": int(dx_px),
            "dy_px_to_origin": int(dy_px),
            "dx_cm_to_origin": float(dx_cm),
            "dy_cm_to_origin": float(dy_cm),
            "orientation_deg": float(obj_orient_deg),
            "theta4_deg": float(theta4_obj)
        })

    # annotate red origin visualization
    box_red = cv2.boxPoints(rect_red); box_red = np.intp(box_red)
    box_red[:, 0] = box_red[:, 0] + x0
    box_red[:, 1] = box_red[:, 1] + y0
    cv2.drawContours(output, [box_red], -1, (0,0,255), 3)
    cv2.circle(output, (red_cx, red_cy), 6, (0,0,255), -1)
    cv2.putText(output, "Origin (0,2) - RED", (red_cx+8, red_cy-10), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 1)
    cv2.arrowedLine(output, (red_cx, red_cy), (min(w-10, red_cx+80), red_cy), (0,0,0), 2, tipLength=0.05)
    cv2.putText(output, "+X (px)", (min(w-10, red_cx+82), red_cy+4), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,0), 1)
    cv2.arrowedLine(output, (red_cx, red_cy), (red_cx, min(h-10, red_cy+80)), (0,0,0), 2, tipLength=0.05)
    cv2.putText(output, "+Y (px)", (red_cx+4, min(h-10, red_cy+92)), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,0), 1)

    cv2.imwrite("output_detected_objects.jpg", output)

    meta = {
        "cm_per_pixel": pixel_to_cm,
        "red_centroid": (red_cx, red_cy),
        "origin_used_for_calc": (int(origin_x), int(origin_y)),
        "red_side_px": side_pixels,
        "real_side_cm": real_side_cm,
        "n_objects": len(results),
        "origin_roi": (int(x0), int(y0), int(x1), int(y1)),
        "origin_found_in_roi": True,
        "ruler_angle_deg": float(ruler_angle)
    }
    return results, meta, output

# -------------------------
# Kinematics + Angle adjust
# -------------------------
def angle_between_vectors(A, B, C):
    A, B, C = np.array(A), np.array(B), np.array(C)
    AB, BC = B - A, C - B
    denom = (np.linalg.norm(AB) * np.linalg.norm(BC))
    if denom == 0:
        return 0.0, 0.0
    cos_theta = np.dot(AB, BC) / denom
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    theta_rad = np.arccos(cos_theta)
    return theta_rad, 180.0 - np.degrees(theta_rad)

def angle_AB_vs_X(Bx, By, degrees=True, range360=True):
    theta_2 = math.atan2(By, Bx)
    if degrees:
        theta_2 = math.degrees(theta_2)
        if range360 and theta_2 < 0:
            theta_2 += 360
    return theta_2

def side_of_vecto(Dx, Dy, Bx, By, Cx, Cy):
    cross = (Bx - Dx) * (Cy - Dy) - (By - Dy) * (Cx - Dx)
    return cross, 1 if cross > 0 else 0

def distance(Ax, Ay, Bx, By):
    return math.hypot(Ax - Bx, Ay - By)

def solve_kinematics(L1, L2, L3, Dx, Dy, theta4_input,
                     deg_step=1.0, tol=1e-6, grouping_eps=1.0, choose_thresh_deg=CHOOSE_THRESH_DEG):
    """
    Return dict with:
      - all_solutions: np.array([...]) (may be empty)
      - chosen_index, chosen (t1,t2,t3), theta4_refs
    """
    # build candidate theta4s (radians)
    theta4 = np.deg2rad([360-theta4_input, theta4_input, 270 - theta4_input, 180 - theta4_input, 90 - theta4_input], dtype=float)
    Cx = Dx + L3 * np.cos(theta4)
    Cy = Dy + L3 * np.sin(theta4)
    Csq = Cx**2 + Cy**2
    R = np.sqrt(Csq)
    A = (L1**2 - L2**2 - Csq) / (2.0 * L2)

    phi = np.arctan2(Cy, Cx)
    arg = np.zeros_like(A)
    mask_R = R > 1e-12
    arg[mask_R] = A[mask_R] / R[mask_R]
    arg = np.clip(arg, -1.0, 1.0)
    delta = np.arccos(arg)

    t2_all = np.concatenate([phi + delta, phi - delta])
    Cx_all = np.tile(Cx, 2)
    Cy_all = np.tile(Cy, 2)

    Bx_all = Cx_all + L2 * np.cos(t2_all)
    By_all = Cy_all + L2 * np.sin(t2_all)

    mask = np.isclose(np.hypot(Bx_all, By_all), L1, atol=tol)
    if not np.any(mask):
        return {"all_solutions": np.array([])}

    solutions = np.stack([Bx_all[mask], By_all[mask], Cx_all[mask], Cy_all[mask]], axis=1)

    # group close solutions
    sol = solutions[:, None, :]
    dist = np.abs(sol - solutions[None, :, :]).sum(axis=2)
    groups = []
    used = np.zeros(len(solutions), dtype=bool)
    for i in range(len(solutions)):
        if used[i]:
            continue
        idx = np.where((dist[i] < grouping_eps) & (~used))[0]
        groups.append(solutions[idx].mean(axis=0))
        used[idx] = True

    results = []
    for soln in groups:
        Bx, By, Cx_v, Cy_v = soln
        theta1 = angle_AB_vs_X(Bx, By)
        if not (theta1 <= 190.0 or theta1 >= 350.0):
            continue

        _, theta_deg_2 = angle_between_vectors((0, 0), (Bx, By), (Cx_v, Cy_v))
        if not (round(theta_deg_2, 2) > 60.0):
            continue

        _, side_flag = side_of_vecto(Dx, Dy, Bx, By, Cx_v, Cy_v)
        if side_flag != 1:
            continue

        if abs(distance(Dx, Dy, Cx_v, Cy_v) - L3) > 0.1:
            continue

        _, theta2_rotation = side_of_vecto(0, 0, Bx, By, Dx, Dy)
        if theta2_rotation == 1:
            theta_deg_2 = 360 - theta_deg_2

        v1 = angle_AB_vs_X(Bx, By)
        v2 = round(theta_deg_2, 2)
        _, theta_deg = angle_between_vectors((Bx, By), (Cx_v, Cy_v), (Dx, Dy))
        v3 = round(theta_deg, 2)
        results.append((v1, v2, v3))

    if len(results) == 0:
        return {"all_solutions": np.array([])}

    results_array = np.array(results)
    chosen_index = 0
    chosen_result = results_array[0]

    theta4_refs = np.array(
        [theta4_input, 270 - theta4_input, 180 - theta4_input, 90 - theta4_input],
        dtype=float
    )

    return {
        "all_solutions": results_array,
        "chosen_index": int(chosen_index),
        "chosen": tuple(map(float, chosen_result)) if len(chosen_result) > 0 else (),
        "theta4_refs": theta4_refs.tolist()
    }

def adjust_angles(t1, t2, t3):
    t1_adj = t1
    if 0.0 <= t1 <= 250.0:
        t1_adj = 180.0 - t1
    elif 340.0 <= t1 <= 360.0:
        t1_adj = 540.0 - t1
    t2_adj = t2 - 90.0
    t3_adj = t3
    return float(t1_adj), float(t2_adj), float(t3_adj)

# ------------------------------------------------------------------
# small helpers and box-mapping
# ------------------------------------------------------------------
def go_to_box(color):
    if color == 'RED':
        return 45,140,90
    elif color == 'BLUE':
        return 45,120,90
    elif color == 'GREEN':
        return 45,120,180
    else:
        return 45,130,90

def adjust(t1_adj, Dy_cm_scaled):
    # heuristic adjust update của bạn (giữ nguyên)
    adjust_3 = float(STEPPER3["angle"]) if STEPPER3.get("angle") is not None else 0.0
    adjust_2 = float(STEPPER2["angle"]) if STEPPER2.get("angle") is not None else 0.0
    if (adjust_3 > t1_adj):
        STEPPER2["angle"] = adjust_2 - abs(t1_adj - adjust_3)/2
    else:
        STEPPER2["angle"] = adjust_2 + abs(t1_adj - adjust_3)/2

# ------------------------------------------------------------------
# Multithreaded mover helper
# ------------------------------------------------------------------
def _thread_wrapper(func, args, exc_list, idx):
    try:
        func(*args)
    except Exception as e:
        exc_list[idx] = e

def run_concurrent_move(step3_angle, step2_angle, servo0_angle, servo1_angle=None,
                        step3_step_per_deg=STEP3_STEP_PER_DEG, step2_step_per_deg=STEP2_STEP_PER_DEG):
    """
    Move STEP3, STEP2 and set servo(s) concurrently using threads.
    Raises RuntimeError if any thread raised an exception.
    """
    exc_list = [None, None, None]  # idx 0 -> step3, 1 -> step2, 2 -> servo(s)

    t_step3 = threading.Thread(
        target=_thread_wrapper,
        args=(move_motor_to_target, (STEPPER3, float(step3_angle), step3_step_per_deg), exc_list, 0),
        daemon=False
    )
    t_step2 = threading.Thread(
        target=_thread_wrapper,
        args=(move_motor_to_target, (STEPPER2, float(step2_angle), step2_step_per_deg), exc_list, 1),
        daemon=False
    )

    def _servo_task():
        # set rot then gripper
        set_servo_angle(SERVO_CHANNELS[0], float(servo0_angle))
        #if servo1_angle is not None:
            #set_servo_angle(SERVO_CHANNELS[1], float(servo1_angle))

    t_servo = threading.Thread(
        target=_thread_wrapper,
        args=(_servo_task, (), exc_list, 2),
        daemon=False
    )

    # start và chờ join
    t_step3.start()
    t_step2.start()
    t_servo.start()

    t_step3.join()
    t_step2.join()
    t_servo.join()

    for e in exc_list:
        if e is not None:
            raise RuntimeError(f"Exception in concurrent move: {e}")
        

if __name__ == "__main__":
    try:
        # 1) STEP1 homing + up
        print("=== STEP1 homing + up ===")
        #stepper1_home_and_up(distance_cm=5, step_per_cm=STEP1_STEP_PER_CM)

        while True:
            try:
                # --- Quyết định có homing STEP2 & STEP3 hay không dựa vào step2_step3_homed ---
                print("=== Homing STEP2 & STEP3 to initial IDLE (conditional) ===")
                # luôn set servo về state an toàn trước khi di chuyển arms
                set_servo_angle(SERVO_CHANNELS[0], float(180))
                set_servo_angle(SERVO_CHANNELS[1], float(80))

                do_homing = False
                # nếu lần đầu (None) thì homing
                if step2_step3_homed is None:
                    do_homing = True
                    reason = "first-run (step2_step3_homed is None)"
                # nếu lần trước có vật (>0) thì homing
                elif step2_step3_homed != 0:
                    do_homing = True
                    reason = f"previous capture had {step2_step3_homed} object(s)"
                else:
                    do_homing = False
                    reason = "previous capture had 0 objects -> skipping homing"

                # Safety: nếu motor chưa có angle (None) thì bắt buộc homing
                if STEPPER2.get("angle") is None or STEPPER3.get("angle") is None:
                    do_homing = True
                    reason = "motor angle unknown -> forcing homing"

                if do_homing:
                    print(f"[HOMING] Performing homing because: {reason}")
                    move_to_angle_after_homing(STEPPER3, 180.0, STEP3_STEP_PER_DEG, STEP3_LIMIT_ANGLE, GPIO.HIGH)
                    move_to_angle_after_homing(STEPPER2, 90.0, STEP2_STEP_PER_DEG, STEP2_LIMIT_ANGLE, GPIO.LOW)
                    print("=== Các stepper đã ở IDLE, sẵn sàng chụp ảnh ===")
                else:
                    print(f"[HOMING] Skipped homing: {reason}")
                    # nếu skip homing, giả sử motor.angle đã có giá trị từ trước; log giá trị hiện tại
                    print(f"[INFO] STEP2 angle={STEPPER2.get('angle')}, STEP3 angle={STEPPER3.get('angle')}")

                # chụp ảnh bằng raspistill
                subprocess.run(["raspistill", "-t", "1000", "-o", "image.jpg"], check=True)

                results, meta, annotated_img = process_image_get_objects(
                    "image.jpg",
                    area_threshold=AREA_THR,
                    low_contrast_thr=LOW_CONTRAST,
                    red_min_area=RED_MIN_AREA,
                    real_side_cm=2.0,
                    origin_box_side=ORIGIN_BOX_SIDE
                )

                # hiển thị preview lên TFT
                try:
                    img_pil = Image.open("output_detected_objects.jpg").resize(device.size)
                    device.display(img_pil)
                except Exception:
                    pass

                # nếu vision lỗi thì coi như không có object (vì yêu cầu dùng số lượng lần chụp trước)
                if results is None:
                    print("Vision error:", meta.get("error"))
                    # cập nhật biến để lần sau quyết định (đặt =0 vì lần chụp này không detect được)
                    step2_step3_homed = 0
                    if annotated_img is not None:
                        img_rgb = cv2.cvtColor(annotated_img, cv2.COLOR_BGR2RGB)
                        img_pil = Image.fromarray(img_rgb).resize(device.size)
                        device.display(img_pil)
                    time.sleep(0.5)
                    continue

                out_img = annotated_img.copy()
                print(f"Found {meta['n_objects']} object(s). Origin used for calc (px): {meta.get('origin_used_for_calc')}")
                print(f"Detected ruler angle (deg) = {meta.get('ruler_angle_deg')}")

                for obj in results:
                    try:
                        Dx_cm = obj["dx_cm_to_origin"]
                        Dy_cm = obj["dy_cm_to_origin"]
                        Dy_cm_scaled = Dy_cm + 2
                        Dx_cm_scaled = -Dx_cm*(1)

                        # use vision theta4 if available
                        theta4_used = obj.get("theta4_deg", THETA4)
                        print(f"Object ID {obj['id']}: using theta4 = {theta4_used:.2f}° (vision)")

                        sol = solve_kinematics(L1, L2, L3, Dx_cm_scaled, Dy_cm_scaled, theta4_used,
                                               deg_step=1.0, tol=1e-6, grouping_eps=1.0, choose_thresh_deg=CHOOSE_THRESH_DEG)

                        if sol.get("all_solutions").size == 0:
                            print(f"Object ID {obj['id']}: NO SOL for Dx={Dx_cm_scaled:.3f}cm, Dy={Dy_cm:.3f}cm with theta4={theta4_used:.2f}")
                            cv2.putText(out_img, "NO SOL", (obj["cx"]+10, obj["cy"]+50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)
                            continue

                        chosen = sol["chosen"]
                        t1_raw = float(chosen[0])
                        t2_raw = float(chosen[1])
                        t3_raw = float(chosen[2])
                        t1_adj, t2_adj, t3_adj = adjust_angles(t1_raw, t2_raw, t3_raw)

                        # annotate image: show used theta4 and adjusted angles
                        cv2.putText(out_img, f"theta4_used={theta4_used:.1f}", (obj["cx"]+8, obj["cy"]+68), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,200,0), 1)
                        text_pos = (obj["cx"] + 10, obj["cy"] + 90)
                        cv2.putText(out_img, f"t1_adj={t1_adj:.1f},t2_adj={t2_adj:.1f},t3={t3_adj:.1f}", text_pos, cv2.FONT_HERSHEY_SIMPLEX, 1, (0,128,0), 2)

                        print(f"Object ID {obj['id']}: raw t1={t1_raw:.2f}, t2={t2_raw:.2f}, t3={t3_raw:.2f} -> adj t1={t1_adj:.2f}, t2={t2_adj:.2f}, t3={t3_adj:.2f} (Dx={Dx_cm_scaled:.3f}cm, Dy={Dy_cm:.3f}cm)")

                        adjust(t1_adj, Dy_cm_scaled)

                        # --- move STEP3, STEP2 và servo đồng thời (pick pose) ---
                        try:
                            run_concurrent_move(step3_angle=t1_adj, step2_angle=t2_adj, servo0_angle=t3_adj, servo1_angle=80)
                        except Exception as e:
                            print("Error during concurrent move to pick pose:", e)
                            # nếu muốn retry có thể thêm ở đây; hiện tại skip object
                            continue

                        # pick: hạ STEP1 xuống + close gripper
                        steps_down = int(4 * 250)
                        GPIO.output(STEPPER1["DIR"], GPIO.HIGH)
                        step_n_steps(STEPPER1, steps_down, PULSE_DELAY, GPIO.HIGH)
                        sweep_servo_angle(SERVO_CHANNELS[1], 80, 160)  # đóng/nhấc tùy cơ cấu
                        steps_up = int(4*250)
                        GPIO.output(STEPPER1["DIR"], GPIO.LOW)
                        step_n_steps(STEPPER1, steps_up, PULSE_DELAY, GPIO.LOW)

                        print(f"Object color: {obj['color']}")
                        tbox_1, tbox_2, tbox_3 = go_to_box(obj['color'])
                        adjust(tbox_1, Dy_cm_scaled = 12)

                        # --- move STEP3, STEP2 và servo đồng thời (go to box) ---
                        try:
                            run_concurrent_move(step3_angle=tbox_1, step2_angle=tbox_2, servo0_angle=tbox_3, servo1_angle=80)
                        except Exception as e:
                            print("Error during concurrent move to box:", e)
                            # decide retry/skip; continue to next object
                            continue

                        # drop sequence
                        set_servo_angle(SERVO_CHANNELS[0], float(tbox_3))
                        time.sleep(1)
                        set_servo_angle(SERVO_CHANNELS[1], float(80))
                        set_servo_angle(SERVO_CHANNELS[0], float(180))

                        end = time.time()
                        print("Thời gian xử lý cho object:", (end - start), "giây")

                    except Exception as e_obj:
                        print(f"Runtime error handling object {obj.get('id')}: {e_obj}")
                        continue

                # optionally save/refresh annotated image on TFT
                try:
                    img_rgb = cv2.cvtColor(out_img, cv2.COLOR_BGR2RGB)
                    img_pil = Image.fromarray(img_rgb).resize(device.size)
                    device.display(img_pil)
                except Exception:
                    pass

                # ---- cập nhật biến step2_step3_homed bằng số object của lần chụp này ----
                try:
                    step2_step3_homed = int(meta.get("n_objects", 0))
                except Exception:
                    step2_step3_homed = 0
                print(f"[STATE] step2_step3_homed updated -> {step2_step3_homed}")

            except KeyboardInterrupt:
                raise
            except Exception as e:
                print("Runtime error in vision loop:", e)
                time.sleep(1.0)
                continue

    except KeyboardInterrupt:
        print("Stopped by user")
    except Exception as e:
        print("Fatal error:", e)
    finally:
        # reset servos to safe state (set duty to 0) and cleanup
        try:
            with i2c_lock:
                for ch in SERVO_CHANNELS:
                    pca.channels[ch].duty_cycle = 0
        except Exception:
            pass
        try:
            pca.deinit()
        except Exception:
            pass
        GPIO.cleanup()
        print("GPIO cleaned up.")