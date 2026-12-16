# Robot + mic array: find the sound source

## Robot Console (PyQt6, one window for everything)
    pip install PyQt6 numpy scipy matplotlib pyserial
    python robot_console.py --pico <Pico IP> --esp <ESP32 IP>       # addresses are remembered afterwards
Both connection statuses, driving (WASD / P / N), map, mic array with live levels and playback, 4-mic TDOA analysis
and USB capture. `plot_window.py` is not needed. The old Tk script still works; run only one of them at a time.

Try it with no hardware:
    python sim_test/virtual_bot.py                                  # terminal 1
    python robot_console.py --pico 127.0.0.1 --esp 127.0.0.1        # terminal 2
(then connect to your real addresses again: the last ones used are remembered)

## Setup
1. Copy these files over your robot laptop folder. KEEP your own `plot_window.py` there (it was not part of what I
   got, so it is not in this zip). `app/` holds unchanged copies of five mic-code modules; `app/__init__.py` is empty.
2. Flash `esp32_console.ino` (only change: it now joins `demowifi_yash`, the Pico's network; was `demowifi`).
   Take the ESP32's IP from its Serial Monitor (115200 baud); an IP is safer than botconsole.local.
3. Edit the top of the laptop script: `PICO_IP`, `ESP32_HOST`, and `SEEK_AREA` (your room).
4. Close the Bot Console (main.py) while seeking: both talk to the same ESP32.
5. **Upload the new `pico-final-working.py` to the Pico** (it changed: onboard goals). With the old file, seek stops and
   says so. `app/` also holds unchanged copies of the mic code's network, audio and plot modules.

## Bench checks before the first run (in this order)
1. Mic angle: put the speaker straight ahead of the robot, press T, type `done` -> about 0 deg.
   Speaker on the robot's right -> about 90. If rotated, set `MIC_MOUNT_YAW_DEG`. If left/right is mirrored, stop:
   the channel order or wiring differs from FL, FR, RR, RL.
2. Mic sync: speaker about 1 m to the array's RIGHT, then `python check_mics.py <ESP32 IP>` and follow the prompt
   (it has you turn the array 180 deg). It should print SYNC OK and bearings near 90 then 270.
   One sample of bus offset (23 us) already costs about 20 deg.
3. Motors / encoders / IMU: drive 1 m and turn 90 deg by hand, compare with the pose shown.
4. Measure the ultrasonic mounts and robot radius (still marked as placeholders in both scripts).

## Use
Play a CONTINUOUS broadband sound (white noise is what the simulation uses). Press N. P or any drive key stops.

1. **Triangulate:** listen, drive to a new checkpoint off to one side, listen again, until the estimate converges.
   A checkpoint the Pico cannot reach is dropped and a different one is picked.
2. **Approach:** only after convergence, drive to a spot beside the source and listen once more. If that side is
   blocked, try another (3 at most), then reposition. After 3 failed approaches (or 30 readings) it gives up.

The robot ends roughly 0.3-0.6 m (centre to source) from the speaker. Readings are saved in `recordings/seek_*`.

## Driving when telemetry drops
The laptop now sends each goal once (`GOTO`); the Pico drives and avoids obstacles by itself until it arrives, is
blocked, or hits the goal's time limit (60 s at most). This covers seek, Go to, Move with a distance, and G.
- **While the link is down, P / STOP cannot reach the robot.** It takes effect when the link returns. Keep the power
  switch within reach.
- Manual WASD driving and turn-on-the-spot (Move with distance 0) still need the link and stop without it.
- Listening needs the robot's heading, so seek waits for telemetry between moves (up to 60 s).
- If the message says the frame changed / the Pico REBOOTED, that is not Wi-Fi: check the battery and the supply to
  the Pico (motor current spikes are a common cause).

## Test without hardware (needs numpy, scipy, matplotlib)
    python sim_test/sil.py              # one mission -> sil_mission.png
    python sim_test/sil.py --n 30       # many missions
    python sim_test/sil.py --n 30 --outage 15 4    # Pico link dies for 4 s out of every 15 s
    python sim_test/fake_esp32.py       # mic client over a real socket

## How it fits together
    ESP32 --audio--> mic_link.py -> doa.py (6-pair GCC-PHAT) -> seek.py (grid localiser + search/approach)
                                                                    |  GOTO x,y (once)
    Pico  <--------------------------------------------------- laptop script   (Pico drives + avoids by itself)
