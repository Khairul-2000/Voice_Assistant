import sounddevice as sd
import numpy as np

def callback(indata, frames, time, status):
    level = np.abs(indata).mean() * 32767
    print(f"Level: {level:.0f}", end='\r')

with sd.InputStream(callback=callback, channels=1):
    input("Press Enter to stop...")