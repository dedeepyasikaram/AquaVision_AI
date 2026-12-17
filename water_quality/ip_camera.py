"""OpenCV connection manager for a single authenticated IP Webcam stream."""

import threading
import time
from typing import Optional

import cv2
import numpy as np
from django.conf import settings


class IPCameraError(Exception):
    """Raised when an IP Webcam cannot be started or read."""


class IPCameraService:
    """Keep one camera reader thread per Django process; requests only poll cached frames."""

    def __init__(self):
        self._lock = threading.RLock()
        self._capture = None
        self._thread = None
        self._stop_event = None
        self._first_frame_event = None
        self._frame: Optional[np.ndarray] = None
        self._frame_time = 0.0
        self._last_access = 0.0
        self._owner_id = None
        self._url = None
        self._error = None

    def start(self, ip_address: str, port: int, owner_id: int) -> None:
        url = f"http://{ip_address}:{port}/video"
        with self._lock:
            if self._thread and self._thread.is_alive():
                if self._owner_id != owner_id or self._url != url:
                    raise IPCameraError("The IP Webcam is already in use by another active session.")
                if not self._error:
                    return
                restart_owner_id = self._owner_id
            else:
                restart_owner_id = None

        if restart_owner_id is not None:
            self.stop(restart_owner_id)

        with self._lock:
            timeout_params = [
                cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
                int(settings.IP_WEBCAM_OPEN_TIMEOUT_MS),
                cv2.CAP_PROP_READ_TIMEOUT_MSEC,
                int(settings.IP_WEBCAM_READ_TIMEOUT_MS),
            ]
            try:
                capture = cv2.VideoCapture(url, cv2.CAP_FFMPEG, timeout_params)
            except cv2.error as exc:
                raise IPCameraError(
                    "OpenCV could not open this IP Webcam stream. Check the IP address, port, and OpenCV installation."
                ) from exc

            if not capture.isOpened():
                capture.release()
                raise IPCameraError(
                    "Could not connect to IP Webcam. Check that the app is streaming and both devices share the same Wi-Fi."
                )

            self._capture = capture
            self._stop_event = threading.Event()
            self._first_frame_event = threading.Event()
            self._frame = None
            self._frame_time = 0.0
            self._last_access = time.monotonic()
            self._owner_id = owner_id
            self._url = url
            self._error = None
            self._thread = threading.Thread(
                target=self._read_frames,
                args=(capture, self._stop_event, self._first_frame_event),
                name="aquavision-ip-webcam",
                daemon=True,
            )
            self._thread.start()
            first_frame_event = self._first_frame_event

        if not first_frame_event.wait(
            max(1.0, settings.IP_WEBCAM_READ_TIMEOUT_MS / 1000.0 + 1.0)
        ):
            self.stop(owner_id)
            raise IPCameraError(
                "Connected to IP Webcam, but no video frame arrived before the timeout. Check the camera stream."
            )

        with self._lock:
            if self._error:
                error = self._error
            elif self._frame is None:
                error = "IP Webcam did not provide a readable video frame."
            else:
                error = None
        if error:
            self.stop(owner_id)
            raise IPCameraError(error)

    def _read_frames(self, capture, stop_event, first_frame_event) -> None:
        try:
            while not stop_event.is_set():
                with self._lock:
                    if time.monotonic() - self._last_access > settings.IP_WEBCAM_IDLE_TIMEOUT_SECONDS:
                        self._error = "Camera preview timed out after inactivity. Start the camera again."
                        stop_event.set()
                        break

                try:
                    ok, frame = capture.read()
                except cv2.error:
                    with self._lock:
                        if not stop_event.is_set():
                            self._error = (
                                "OpenCV could not read an IP Webcam frame. Check the phone app and Wi-Fi connection."
                            )
                    break
                if not ok or frame is None or frame.size == 0:
                    with self._lock:
                        if not stop_event.is_set():
                            self._error = (
                                "IP Webcam stopped sending frames. Check the phone app and Wi-Fi connection."
                            )
                    break

                with self._lock:
                    if not stop_event.is_set():
                        self._frame = frame
                        self._frame_time = time.monotonic()
                        first_frame_event.set()
        finally:
            capture.release()
            with self._lock:
                if self._capture is capture:
                    self._capture = None
                first_frame_event.set()

    def get_jpeg(self, owner_id: int, quality: int = 78) -> Optional[bytes]:
        with self._lock:
            if self._owner_id != owner_id:
                raise IPCameraError("Start the IP Webcam before requesting a preview.")
            if self._error:
                raise IPCameraError(self._error)
            if self._frame is None:
                return None
            if time.monotonic() - self._frame_time > settings.IP_WEBCAM_READ_TIMEOUT_MS / 1000.0 + 2:
                self._error = "IP Webcam stopped sending fresh frames. Check the phone app and Wi-Fi connection."
                raise IPCameraError(self._error)
            frame = self._frame.copy()
            self._last_access = time.monotonic()

        try:
            ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
        except cv2.error as exc:
            raise IPCameraError("OpenCV could not encode the camera frame.") from exc
        if not ok:
            raise IPCameraError("OpenCV could not encode the camera frame.")
        return encoded.tobytes()

    def stop(self, owner_id: int) -> None:
        with self._lock:
            if self._owner_id != owner_id:
                return
            stop_event = self._stop_event
            thread = self._thread
            capture = self._capture
            if stop_event:
                stop_event.set()

        if thread and thread is not threading.current_thread():
            timeout = settings.IP_WEBCAM_READ_TIMEOUT_MS / 1000.0 + 1.0
            thread.join(timeout=max(1.0, timeout))
            if thread.is_alive() and capture is not None:
                capture.release()
                thread.join(timeout=1.0)

        with self._lock:
            if self._owner_id == owner_id:
                self._capture = None
                self._thread = None
                self._stop_event = None
                self._first_frame_event = None
                self._frame = None
                self._frame_time = 0.0
                self._last_access = 0.0
                self._owner_id = None
                self._url = None
                self._error = None


camera_service = IPCameraService()
