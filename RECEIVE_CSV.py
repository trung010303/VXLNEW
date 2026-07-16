#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RECEIVE_CSV.py - Hung file CSV tu ESP32 (dang chay FILE B - main_LAY.c)
=====================================================================
Cach dung:
    1. Nap main_LAY.c vao ESP32 (file chi doc the SD)
    2. Dong Serial Monitor cua PlatformIO
    3. Sua COM_PORT ben duoi cho dung
    4. Chay: python RECEIVE_CSV.py
    5. Bam RST tren board -> ESP32 tu doc file the SD gui ra -> luu vao may

    KHONG can dat ngon tay, KHONG do lai - chi lay file da co san.
"""

import serial
import sys

# ===== CAU HINH =====
COM_PORT = "COM3"          # sua cho dung cong cua ban
BAUD_RATE = 115200
OUTPUT_FILE = "max30102_test_1.csv"

MARK_START = "<<<CSV_START>>>"
MARK_END   = "<<<CSV_END>>>"
MARK_ERROR = "<<<CSV_ERROR>>>"


def is_csv_data(line):
    if line.startswith(("I (", "W (", "E (", "D (")):
        return False
    if not line.strip():
        return False
    if line[0].isdigit() or line.startswith("Time_ms"):
        return True
    return False


def main():
    print(f"Dang mo cong {COM_PORT} @ {BAUD_RATE}...")
    try:
        ser = serial.Serial(COM_PORT, BAUD_RATE, timeout=1)
    except serial.SerialException as e:
        print(f"LOI: Khong mo duoc cong {COM_PORT}")
        print(f"  Chi tiet: {e}")
        print(f"  -> Da dong Serial Monitor cua PlatformIO chua?")
        sys.exit(1)

    print("Da ket noi.")
    print(">>> BAM NUT RST TREN BOARD ESP32 <<<")
    print("(ESP32 se tu doc file the SD gui ra - khong can dat tay)")
    print("-" * 50)

    capturing = False
    csv_lines = []

    try:
        while True:
            raw = ser.readline()
            if not raw:
                continue
            text = raw.decode("utf-8", errors="ignore").strip()

            if MARK_ERROR in text:
                print("LOI: The SD chua co file! Hay chay FILE DO (main_DO.c) truoc.")
                break

            if MARK_START in text:
                capturing = True
                csv_lines = []
                print("[+] Bat dau nhan file tu the SD...")
                continue

            if MARK_END in text:
                print("[+] Nhan xong!")
                break

            if capturing:
                if is_csv_data(text):
                    csv_lines.append(text)
                    if text.startswith("Time_ms"):
                        print(f"  Header: {text}")
                    elif len(csv_lines) % 50 == 0:
                        print(f"  Da nhan {len(csv_lines)} dong...")
            else:
                if text:
                    print(f"[ESP32] {text}")

    except KeyboardInterrupt:
        print("\nDa dung (Ctrl+C).")
    finally:
        ser.close()

    if csv_lines:
        with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
            f.write("\n".join(csv_lines) + "\n")
        print("-" * 50)
        print(f"DA LUU: {OUTPUT_FILE}")
        print(f"  So dong: {len(csv_lines) - 1} mau (+ 1 header)")
        print(f"  Gio chay: python MASTER_ADVANCED.py")
    else:
        print("Khong nhan duoc du lieu. Kiem tra da nap main_LAY.c va bam RST chua.")


if __name__ == "__main__":
    main()
