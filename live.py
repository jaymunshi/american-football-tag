"""Tag a play while it plays at full speed. The detector only ever sees the newest picture; nothing is prepared in advance.

The screen shows the video a little late (--delay), so rings can use what was seen a moment later. Press q to stop.
"""
import argparse
import threading
import time

import cv2
import numpy as np

from tagger import HEIGHT, WIDTH, Tagger, draw, open_video, read

WINDOW = "Ground Control Labs: football"


def open_window(monitor):
    import mss
    with mss.MSS() as screens:
        if not 0 < monitor < len(screens.monitors):
            raise SystemExit(f"There is no screen {monitor}")
        screen = screens.monitors[monitor]
    scale = min(1, (screen["height"] - 120) / HEIGHT, screen["width"] / WIDTH)
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, int(WIDTH * scale), int(HEIGHT * scale))
    cv2.moveWindow(WINDOW, screen["left"] + (screen["width"] - int(WIDTH * scale)) // 2, screen["top"] + 30)


def play(path, start=0, delay=.6, monitor=1):
    """Plays the video and returns {picture number: rings as they were shown}."""
    video = open_video(path)
    fps = video.get(cv2.CAP_PROP_FPS) or 30
    video.set(cv2.CAP_PROP_POS_FRAMES, start)
    ok, picture = read(video)
    if not ok:
        raise SystemExit("No picture at that start point")
    video.set(cv2.CAP_PROP_POS_FRAMES, start)
    tagger = Tagger()
    for _ in range(2):  # the first looks are slow
        tagger.detect(picture)
    if monitor:
        open_window(monitor)

    pictures, lock, last = {}, threading.Lock(), [None]
    began = time.perf_counter() + .2

    def feed():
        number = start
        while True:
            ok, picture = read(video)
            if not ok:
                last[0] = number - 1
                return
            time.sleep(max(0, began + (number - start) / fps - time.perf_counter()))
            tagger.camera(number, picture)
            with lock:
                pictures[number] = picture
                pictures.pop(number - int((delay + 1.2) * fps), None)
            number += 1

    def look():
        done = -1
        while last[0] is None or done < last[0]:
            with lock:
                newest = max(pictures, default=-1)
                picture = pictures.get(newest)
            if newest <= done:
                time.sleep(.002)
                continue
            tagger.look(newest, picture)
            done = newest

    for job in (feed, look):
        threading.Thread(target=job, daemon=True).start()

    shown, current = {}, start - 1
    note = f"live, {delay:.1f} s delay" if delay else "live, no delay"
    while last[0] is None or current < last[0]:
        number = int(start + (time.perf_counter() - began - delay) * fps)
        if last[0] is not None:
            number = min(number, last[0])
        with lock:
            picture = pictures.get(number)
        if number <= current or picture is None:
            time.sleep(.002)
            continue
        shown[number] = tagger.rings(number)
        current = number
        if monitor:
            cv2.imshow(WINDOW, draw(picture, shown[number], note))
            if cv2.waitKey(1) == ord("q"):
                break
    if monitor:
        cv2.destroyAllWindows()
    print(f"detector {np.median(tagger.look_ms):.0f} ms, camera {np.median(tagger.camera_ms):.0f} ms a picture; "
          f"looked at {len(tagger.looked)} pictures, showed {len(shown)}")
    return shown


def main():
    options = argparse.ArgumentParser(description=__doc__)
    options.add_argument("video")
    options.add_argument("--start", type=int, default=0, help="first picture")
    options.add_argument("--delay", type=float, default=.6, help="seconds")
    options.add_argument("--monitor", type=int, default=1, help="which screen; 0 = no window, only measure")
    options = options.parse_args()
    play(options.video, options.start, options.delay, options.monitor)


if __name__ == "__main__":
    main()
