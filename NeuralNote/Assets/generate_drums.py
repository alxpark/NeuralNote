import wave
import struct
import math
import random

SR = 44100

def write_wav(filename, samples):
    with wave.open(filename, 'w') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        data = bytearray()
        for s in samples:
            val = max(-1.0, min(1.0, s))
            data.extend(struct.pack('<h', int(val * 32767.0)))
        wf.writeframes(data)

def gen_kick():
    samples = []
    length = int(SR * 0.5)
    for i in range(length):
        t = i / SR
        env = math.exp(-t * 15.0)
        freq = 40.0 + 100.0 * math.exp(-t * 30.0)
        phase = 2.0 * math.pi * freq * t
        s = math.sin(phase) * env
        samples.append(s)
    write_wav("drum_kick.wav", samples)

def gen_snare():
    samples = []
    length = int(SR * 0.4)
    for i in range(length):
        t = i / SR
        env_tone = math.exp(-t * 20.0)
        env_noise = math.exp(-t * 10.0)
        tone = math.sin(2.0 * math.pi * 180.0 * t) * env_tone * 0.5
        noise = (random.random() * 2.0 - 1.0) * env_noise * 0.5
        samples.append(tone + noise)
    write_wav("drum_snare.wav", samples)

def gen_noise(duration_sec, decay, hp_cutoff=None):
    samples = []
    length = int(SR * duration_sec)
    last_out = 0.0
    for i in range(length):
        t = i / SR
        env = math.exp(-t * decay)
        noise = (random.random() * 2.0 - 1.0)
        if hp_cutoff:
            rc = 1.0 / (2 * math.pi * hp_cutoff)
            dt = 1.0 / SR
            alpha = dt / (rc + dt)
            noise = alpha * noise + (1 - alpha) * last_out
            last_out = noise
            out = (random.random() * 2.0 - 1.0) - noise # Highpass
        else:
            out = noise
        samples.append(out * env * 0.4)
    return samples

def gen_hihat_closed():
    write_wav("drum_closed_hh.wav", gen_noise(0.2, 40.0, 5000.0))

def gen_hihat_open():
    write_wav("drum_open_hh.wav", gen_noise(0.6, 5.0, 5000.0))

def gen_tom(filename, f_start, f_end, decay):
    samples = []
    length = int(SR * 0.8)
    for i in range(length):
        t = i / SR
        env = math.exp(-t * decay)
        freq = f_end + (f_start - f_end) * math.exp(-t * decay * 2.0)
        s = math.sin(2.0 * math.pi * freq * t) * env
        samples.append(s)
    write_wav(filename, samples)

def gen_crash():
    samples = []
    length = int(SR * 2.0)
    for i in range(length):
        t = i / SR
        env = math.exp(-t * 2.0)
        n = (random.random() * 2.0 - 1.0)
        # Add metallic rings
        m = 0
        for f in [400, 600, 850, 1200]:
            m += math.sin(2.0 * math.pi * f * t)
        out = (n * 0.5 + m * 0.1) * env
        samples.append(out)
    write_wav("drum_crash.wav", samples)

def gen_ride():
    samples = []
    length = int(SR * 2.0)
    for i in range(length):
        t = i / SR
        env = math.exp(-t * 3.0)
        m = 0
        for f in [355, 412, 630, 843]:
            m += math.sin(2.0 * math.pi * f * t)
        out = m * 0.2 * env
        samples.append(out)
    write_wav("drum_ride.wav", samples)

if __name__ == "__main__":
    gen_kick()
    gen_snare()
    gen_hihat_closed()
    gen_hihat_open()
    gen_tom("drum_low_tom.wav", 130, 65, 5.0)
    gen_tom("drum_mid_tom.wav", 180, 90, 6.0)
    gen_tom("drum_high_tom.wav", 240, 120, 7.0)
    gen_crash()
    gen_ride()
    print("Drum generation complete.")
