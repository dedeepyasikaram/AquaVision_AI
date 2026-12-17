(() => {
  const panel = document.getElementById("ipWebcamPanel");
  if (!panel) return;

  const ipInput = document.getElementById("ipWebcamAddress");
  const portInput = document.getElementById("ipWebcamPort");
  const status = document.getElementById("ipWebcamStatus");
  const livePreview = document.getElementById("ipWebcamLivePreview");
  const placeholder = document.getElementById("ipWebcamPlaceholder");
  const errorBox = document.getElementById("ipWebcamError");
  const capturePreviewWrap = document.getElementById("ipWebcamCapturedWrap");
  const capturePreview = document.getElementById("ipWebcamCapturedPreview");
  const startButton = document.getElementById("ipWebcamStart");
  const stopButton = document.getElementById("ipWebcamStop");
  const captureButton = document.getElementById("ipWebcamCapture");
  const savedImageField = document.getElementById("user_pre_saved_image");
  const capturedDataField = document.getElementById("webcam_image_data");
  const uploadField = document.getElementById("userWaterImage");
  const snapMessage = document.getElementById("snapMsg");

  let running = false;
  let polling = false;
  let streamId = 0;
  let liveObjectUrl = "";

  function setStatus(label, colorClass) {
    status.textContent = label;
    status.className = `badge rounded-pill text-bg-${colorClass}`;
  }

  function showError(message) {
    errorBox.textContent = message;
    errorBox.classList.remove("d-none");
  }

  function clearError() {
    errorBox.textContent = "";
    errorBox.classList.add("d-none");
  }

  async function post(url, formData) {
    const response = await fetch(url, {
      method: "POST",
      headers: { "X-CSRFToken": getCsrfToken() },
      body: formData,
      credentials: "same-origin"
    });
    const result = await response.json();
    if (!response.ok) {
      throw new Error(result.message || "The camera request failed.");
    }
    return result;
  }

  function clearLivePreview() {
    livePreview.classList.add("d-none");
    livePreview.removeAttribute("src");
    placeholder.classList.remove("d-none");
    if (liveObjectUrl) {
      URL.revokeObjectURL(liveObjectUrl);
      liveObjectUrl = "";
    }
  }

  async function pollFrame(currentStreamId) {
    if (!running || polling) return;
    polling = true;
    try {
      const response = await fetch(panel.dataset.frameUrl, {
        cache: "no-store",
        credentials: "same-origin"
      });
      if (!running || currentStreamId !== streamId) return;
      if (response.status === 204) {
        setStatus("Waiting for video", "warning");
      } else if (!response.ok) {
        const result = await response.json();
        throw new Error(result.message || "The camera stream disconnected.");
      } else {
        const frameBlob = await response.blob();
        if (!running || currentStreamId !== streamId) return;
        const frameUrl = URL.createObjectURL(frameBlob);
        const oldUrl = liveObjectUrl;
        liveObjectUrl = frameUrl;
        livePreview.src = frameUrl;
        livePreview.classList.remove("d-none");
        placeholder.classList.add("d-none");
        if (oldUrl) URL.revokeObjectURL(oldUrl);
        setStatus("Connected", "success");
        captureButton.disabled = false;
      }
    } catch (error) {
      if (currentStreamId !== streamId) return;
      running = false;
      captureButton.disabled = true;
      stopButton.disabled = true;
      startButton.disabled = false;
      clearLivePreview();
      setStatus("Disconnected", "danger");
      showError(error.message);
      return;
    } finally {
      if (currentStreamId === streamId) polling = false;
    }
    if (running && currentStreamId === streamId) {
      window.setTimeout(() => pollFrame(currentStreamId), 700);
    }
  }

  startButton.addEventListener("click", async () => {
    clearError();
    streamId += 1;
    startButton.disabled = true;
    setStatus("Connecting…", "warning");
    const formData = new FormData();
    formData.append("ip_address", ipInput.value.trim());
    formData.append("port", portInput.value);
    try {
      await post(panel.dataset.startUrl, formData);
      running = true;
      stopButton.disabled = false;
      captureButton.disabled = true;
      setStatus("Connected; loading preview", "success");
      pollFrame(streamId);
    } catch (error) {
      startButton.disabled = false;
      setStatus("Not connected", "secondary");
      showError(error.message);
    }
  });

  stopButton.addEventListener("click", async () => {
    streamId += 1;
    running = false;
    polling = false;
    stopButton.disabled = true;
    captureButton.disabled = true;
    clearLivePreview();
    try {
      await post(panel.dataset.stopUrl, new FormData());
      setStatus("Stopped", "secondary");
    } catch (error) {
      setStatus("Stopped", "secondary");
      showError(error.message);
    } finally {
      startButton.disabled = false;
    }
  });

  captureButton.addEventListener("click", async () => {
    clearError();
    captureButton.disabled = true;
    const label = captureButton.textContent;
    captureButton.textContent = "Capturing…";
    try {
      const result = await post(panel.dataset.captureUrl, new FormData());
      savedImageField.value = result.filename;
      capturedDataField.value = "";
      if (uploadField) uploadField.value = "";
      capturePreview.src = result.image_url;
      capturePreviewWrap.classList.remove("d-none");
      if (snapMessage) {
        snapMessage.textContent = "IP Webcam image saved. Ready for prediction.";
      }
    } catch (error) {
      showError(error.message);
    } finally {
      captureButton.textContent = label;
      captureButton.disabled = !running;
    }
  });

  window.addEventListener("pagehide", () => {
    if (!running) return;
    const csrf = getCsrfToken();
    fetch(panel.dataset.stopUrl, {
      method: "POST",
      headers: { "X-CSRFToken": csrf },
      body: new FormData(),
      credentials: "same-origin",
      keepalive: true
    });
  });
})();
