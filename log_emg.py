import serial
import csv
import time
from datetime import datetime

# Config
PORT = 'COM3'
BAUD = 115200
OUTPUT_FILE = 'emg_data_test2.csv'

def log_session(label, duration=5):
    print(f"\nGet ready to perform a {label} curl...")
    for i in range(3, 0, -1):
        print(f"{i}...")
        time.sleep(1)
    print("GO!")

    samples = []
    start = time.time()
    while time.time() - start < duration:
        line = ser.readline().decode('utf-8').strip()
        try:
            # Parse "Min:0,Max:1023,Bicep:300,Shoulder:310"
            parts = {}
            for part in line.split(','):
                k, v = part.split(':')
                parts[k] = int(v)
            samples.append({
                'timestamp': time.time(),
                'bicep': parts['Bicep'],
                'shoulder': parts['Shoulder'],
                'label': label
            })
        except:
            pass

    print(f"Recorded {len(samples)} samples.")
    return samples

# Main
all_samples = []

print("EMG Data Logger")
print("===============")

with serial.Serial(PORT, BAUD, timeout=2) as ser:
    time.sleep(2)  # Let Arduino settle
    ser.reset_input_buffer()

    while True:
        print("\nWhat type of curl are you about to perform?")
        print("  1 = Clean curl")
        print("  2 = Cheat curl")
        print("  q = Quit and save")
        choice = input("Choice: ").strip()

        if choice == '1':
            all_samples += log_session('clean')
        elif choice == '2':
            all_samples += log_session('cheat')
        elif choice == 'q':
            break

# Save to CSV
with open(OUTPUT_FILE, 'a', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=['timestamp', 'bicep', 'shoulder', 'label'])
    writer.writeheader()
    writer.writerows(all_samples)

print(f"\nSaved {len(all_samples)} samples to {OUTPUT_FILE}")