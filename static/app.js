const $ = (id) => document.getElementById(id);
const video = $("camera");
const canvas = $("overlay");
const overlay = canvas.getContext("2d");
const capture = document.createElement("canvas");
const captureContext = capture.getContext("2d", { alpha: false });
const transcript = $("transcript");
const cameraButton = $("camera-button");
const demoButton = $("demo-button");
const recognitionMode = $("recognition-mode");
const translateNow = $("translate-now");
const cameraStatus = $("camera-status");
const cameraMessage = $("camera-message");
const guide = $("guide");
const links = [
  [0, 1, 2, 3, 4], [0, 5, 6, 7, 8], [5, 9, 10, 11, 12],
  [9, 13, 14, 15, 16], [13, 17, 18, 19, 20], [17, 0],
];
const settings = { confidence: 0.8, margin: 0.12, hold: 550, release: 320, frameInterval: 95 };

let stream = null;
let mode = "off";
let generation = 0;
let frameRequest = null;
let timer = null;
let candidate = null;
let locked = null;
let releasedAt = null;
let scores = null;
let modelAvailable = null;
let clip = [];
let leadIn = [];
let lastActive = 0;
let minimumFrames = 10;
let sentenceRun = 0;
let pending = 0;
let translationQueue = Promise.resolve();

const isSentenceMode = () => recognitionMode.value === "sentence";

function setText(element, value) {
  if (element.textContent !== value) element.textContent = value;
}

function syncTranscript() {
  $("copy").disabled = transcript.value.length === 0;
  $("clear").disabled = transcript.value.length === 0;
}

function append(text) {
  transcript.value += text.slice(0, transcript.maxLength - transcript.value.length);
  if (document.activeElement !== transcript) transcript.scrollTop = transcript.scrollHeight;
  syncTranscript();
}

function prediction(letter, state, confidence = null) {
  setText($("letter"), letter ?? "–");
  setText($("prediction-state"), state);
  $("confidence").hidden = confidence === null;
  if (confidence !== null) {
    const percent = Math.round(confidence * 100);
    setText($("score"), percent + "%");
    $("confidence-bar").value = percent;
  }
}

function draw(points = [], secondHand) {
  overlay.clearRect(0, 0, canvas.width, canvas.height);
  drawHand(points);
  if (secondHand) drawHand(secondHand);
}

function drawHand(points) {
  if (points.length !== 21) return;
  overlay.strokeStyle = "#d4bdfd";
  overlay.lineWidth = Math.max(2, canvas.width / 230);
  overlay.lineCap = "round";
  const coordinates = points.map(([x, y]) => [x * canvas.width, y * canvas.height]);
  for (const chain of links) {
    overlay.beginPath();
    overlay.moveTo(...coordinates[chain[0]]);
    for (const joint of chain.slice(1)) overlay.lineTo(...coordinates[joint]);
    overlay.stroke();
  }
  overlay.fillStyle = "#f0e5ff";
  for (const [x, y] of coordinates) {
    overlay.beginPath();
    overlay.arc(x, y, overlay.lineWidth * 0.83, 0, Math.PI * 2);
    overlay.fill();
  }
}

function present(next) {
  mode = next;
  const isLive = next === "live";
  const isDemo = next === "demo";
  const opening = next === "opening";
  cameraStatus.dataset.mode = next;
  setText(cameraStatus.lastChild, isLive ? " Camera on" : isDemo ? " Demo mode" : opening ? " Connecting" : " Camera off");
  cameraButton.disabled = opening;
  setText(cameraButton.querySelector("span"), isLive ? "Stop camera" : opening ? "Starting camera…" : "Start camera");
  demoButton.lastChild.textContent = isDemo ? " Stop demo" : " Try a demo";
  video.hidden = canvas.hidden = !isLive;
  translateNow.hidden = !isLive || !isSentenceMode();
  $("camera-idle").hidden = isLive;
  setText($("finder-heading"), isDemo ? "Sample transcript" : opening ? "Connecting to your camera" : "Your camera is off");
  setText($("finder-copy"), isDemo ? "Watch how letters build into text." : opening ? "Allow camera access in your browser." : "Start your camera to see your hand here.");
}

function resetRecognition() {
  candidate = locked = releasedAt = scores = null;
  clip = [];
  leadIn = [];
  lastActive = 0;
  translateNow.disabled = true;
  draw();
  prediction(null, "Waiting for input");
}

function stop(message = "") {
  generation += 1;
  window.clearTimeout(timer);
  frameRequest?.abort();
  frameRequest = null;
  if (stream) {
    for (const track of stream.getTracks()) track.stop();
    stream = null;
  }
  video.srcObject = null;
  resetRecognition();
  present("off");
  setText(cameraMessage, message);
}

function update(result, now) {
  draw(result.landmarks);
  if (modelAvailable !== result.model) {
    modelAvailable = result.model;
    setText(cameraMessage, result.model ? "" : "Hand tracking is ready. Train the classifier to enable letter recognition.");
    if (!result.model) candidate = locked = releasedAt = scores = null;
  }
  if (!result.landmarks.length) {
    candidate = scores = null;
    setText($("letter-announcement"), "");
    releasedAt ??= now;
    if (now - releasedAt >= settings.release) locked = null;
    prediction(null, "Show one hand");
    return;
  }
  releasedAt = null;
  if (!result.scores.length) {
    prediction(null, "Hand detected · classifier unavailable");
    return;
  }
  scores = result.scores.map((score, index) => scores ? 0.54 * scores[index] + 0.46 * score : score);
  const ranking = scores.map((score, index) => [score, index]).sort((a, b) => b[0] - a[0]);
  const [confidence, index] = ranking[0];
  const label = result.labels[index];
  if (confidence < settings.confidence || confidence - ranking[1][0] < settings.margin) {
    candidate = null;
    prediction(null, "Hold a clear sign");
    return;
  }
  if (label === locked) {
    candidate = null;
    prediction(label, "Added to transcript", confidence);
    return;
  }
  if (candidate?.label !== label || now - candidate.last > 450) {
    candidate = { label, since: now, last: now, frames: 0 };
  }
  candidate.last = now;
  candidate.frames += 1;
  if (now - candidate.since >= settings.hold && candidate.frames >= 3) {
    append(label);
    setText($("letter-announcement"), label + " added to transcript.");
    locked = label;
    candidate = null;
    prediction(label, "Added to transcript", confidence);
  } else {
    prediction(label, "Hold to add", confidence);
  }
}

function usableClip(samples) {
  return samples.length >= minimumFrames && samples.at(-1).now - samples[0].now >= 900;
}

function submitSentence(keepTail = false) {
  if (!usableClip(clip)) return;
  const samples = keepTail ? clip : clip.filter(({ now }) => now <= lastActive + 400);
  clip = [];
  leadIn = [];
  translateNow.disabled = true;
  if (!usableClip(samples)) return;
  if (pending >= 2) {
    setText(cameraMessage, "Still translating earlier phrases. Pause before starting the next one.");
    return;
  }
  const run = sentenceRun;
  const width = samples[0].features.length + 1;
  const payload = new ArrayBuffer(samples.length * width * 4);
  const binary = new DataView(payload);
  samples.forEach(({ now, features }, row) => {
    binary.setFloat32(row * width * 4, (now - samples[0].now) / 1000, true);
    features.forEach((value, i) => binary.setFloat32((row * width + i + 1) * 4, value, true));
  });
  pending += 1;
  prediction("…", "Translating");
  translationQueue = translationQueue.then(async () => {
    if (run !== sentenceRun) return;
    try {
      const response = await fetch("/api/sentence/translate", {
        method: "POST", headers: { "Content-Type": "application/octet-stream" }, body: payload,
      });
      const result = await response.json();
      if (run !== sentenceRun) return;
      if (!response.ok) throw new Error(result.error);
      if (result.text) {
        append((transcript.value.trim() && !transcript.value.endsWith("\n") ? "\n" : "") + result.text);
        setText($("letter-announcement"), result.text);
        setText(cameraMessage, "");
        if (!clip.length) prediction("✓", "Added to transcript");
      } else {
        setText(cameraMessage, "No translation returned. Try a shorter phrase.");
      }
    } catch (error) {
      if (run === sentenceRun) setText(cameraMessage, error.message || "Translation was unavailable.");
    }
  }).finally(() => { pending -= 1; });
}

function updateSentence(result, now) {
  draw(...result.hands);
  minimumFrames = result.minimum_frames ?? 10;
  if (!result.model) {
    if (modelAvailable !== false) {
      setText(cameraMessage, "Sentence tracking is ready. Train the sentence model to enable translation.");
      modelAvailable = false;
    }
    prediction(null, result.body ? "Tracking · model needed" : "Show your upper body");
    return;
  }
  if (modelAvailable !== true) {
    modelAvailable = true;
    setText(cameraMessage, "");
  }
  const item = { now, features: result.features };
  if (result.active) {
    if (!clip.length) clip.push(...leadIn.filter(({ now: time }) => now - time <= 400));
    lastActive = now;
  }
  if (!clip.length && !result.active) {
    leadIn = [...leadIn.slice(-4), item];
    if (!pending) prediction(null, result.body ? "Ready for a phrase" : "Show your upper body");
    return;
  }
  clip.push(item);
  translateNow.disabled = !usableClip(clip);
  if (now - lastActive >= 800) {
    submitSentence();
    clip = [];
    leadIn = [];
    if (!pending) prediction(null, "Ready for a phrase");
  } else if (clip.length >= 180 || now - clip[0].now >= 17500) {
    submitSentence();
  } else {
    prediction("…", "Capturing phrase");
  }
}

async function sample(run) {
  if (run !== generation || mode !== "live") return;
  const started = performance.now();
  try {
    if (video.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA && video.videoWidth) {
      const sentence = isSentenceMode();
      const scale = Math.min(1, (sentence ? 640 : 480) / Math.max(video.videoWidth, video.videoHeight));
      const width = Math.round(video.videoWidth * scale);
      const height = Math.round(video.videoHeight * scale);
      if (capture.width !== width || capture.height !== height) {
        canvas.width = capture.width = width;
        canvas.height = capture.height = height;
      }
      captureContext.drawImage(video, 0, 0, width, height);
      const frame = await new Promise((resolve) => capture.toBlob(resolve, "image/jpeg", 0.8));
      if (run !== generation) return;
      frameRequest = new AbortController();
      const path = sentence ? "/api/sentence/frame" : "/api/predict";
      const response = await fetch(path, { method: "POST", body: frame, signal: frameRequest.signal });
      const result = await response.json();
      if (run !== generation) return;
      if (sentence === isSentenceMode()) {
        if (!response.ok) throw new Error(result.error || "Camera processing failed.");
        if (sentence) updateSentence(result, started);
        else update(result, started);
      }
    }
  } catch (error) {
    if (run !== generation) return;
    stop(error.message || "Camera processing stopped. Try starting the camera again.");
    return;
  }
  const interval = isSentenceMode() ? 100 : settings.frameInterval;
  const wait = Math.max(0, interval - (performance.now() - started));
  timer = window.setTimeout(() => sample(run), wait);
}

async function startCamera() {
  stop();
  const run = generation;
  present("opening");
  try {
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error("Camera access requires a supported browser on localhost or HTTPS.");
    }
    const acquired = await navigator.mediaDevices.getUserMedia({
      audio: false, video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } },
    });
    if (run !== generation) {
      acquired.getTracks().forEach((track) => track.stop());
      return;
    }
    stream = acquired;
    acquired.getVideoTracks()[0].addEventListener("ended", () => {
      if (run === generation) stop("The camera disconnected.");
    }, { once: true });
    video.srcObject = stream;
    await video.play();
    if (run !== generation) return;
    present("live");
    modelAvailable = null;
    sample(run);
  } catch (error) {
    if (run !== generation) return;
    const messages = {
      NotAllowedError: "Camera access was denied. Allow it in your browser and try again.",
      NotFoundError: "No camera was found.",
      NotReadableError: "The camera is in use or unavailable.",
    };
    stop(messages[error.name] ?? error.message);
  }
}

function startDemo() {
  sentenceRun += 1;
  stop();
  present("demo");
  setText(cameraMessage, "Demo uses sample letters.");
  const sentence = isSentenceMode();
  const sample = sentence ? "Hello! I’m learning sign language." : "HELLO";
  const phrase = (transcript.value && !/\s$/.test(transcript.value) ? (sentence ? "\n" : " ") : "") + sample;
  const pieces = sentence ? phrase.match(/\s*\S+\s*/g) : Array.from(phrase);
  let next = 0;
  function type() {
    if (next === pieces.length) {
      stop("Demo complete. You can edit or copy the transcript.");
      return;
    }
    const piece = pieces[next++];
    if (sentence) prediction("…", "Sample sentence");
    else if (piece !== " ") prediction(piece, "Sample letter");
    append(piece);
    timer = window.setTimeout(type, 480);
  }
  timer = window.setTimeout(type, 200);
}

cameraButton.addEventListener("click", () => {
  if (mode === "live") {
    if (isSentenceMode()) submitSentence(true);
    stop();
  } else startCamera();
});
demoButton.addEventListener("click", () => mode === "demo" ? stop() : startDemo());
translateNow.addEventListener("click", () => submitSentence(true));
recognitionMode.addEventListener("change", () => {
  sentenceRun += 1;
  modelAvailable = null;
  if (mode === "demo") stop();
  resetRecognition();
  setText(cameraMessage, "");
  const sentence = isSentenceMode();
  translateNow.hidden = !sentence || mode !== "live";
  setText($("prediction-label"), sentence ? "Sentence capture" : "Current sign");
  transcript.placeholder = sentence ? "Translations will appear here…" : "Recognized letters will appear here…";
  const tip = $("mode-tip");
  setText(tip.querySelector("strong"), sentence ? "Keep your upper body in frame." : "Give each letter a moment.");
  tip.lastChild.textContent = sentence
    ? " Sign a phrase, then lower your hands or choose Translate now."
    : " Hold a sign steady, then lower your hand before repeating the same letter.";
});
transcript.addEventListener("input", syncTranscript);
$("space").addEventListener("click", () => append(" "));
$("backspace").addEventListener("click", () => {
  const chars = Array.from(transcript.value);
  chars.pop();
  transcript.value = chars.join("");
  syncTranscript();
});
$("clear").addEventListener("click", () => {
  sentenceRun += 1;
  resetRecognition();
  transcript.value = "";
  syncTranscript();
  setText($("transcript-message"), "Transcript cleared.");
});
$("copy").addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(transcript.value);
    setText($("transcript-message"), "Transcript copied.");
  } catch {
    transcript.focus();
    transcript.select();
    setText($("transcript-message"), "Text selected. Use your browser’s copy shortcut.");
  }
});
$("open-guide").addEventListener("click", () => guide.showModal());
$("open-letters").addEventListener("click", () => {
  guide.showModal();
  $("supported").scrollIntoView({ block: "nearest" });
});
$("close-guide").addEventListener("click", () => guide.close());
window.addEventListener("pagehide", () => {
  sentenceRun += 1;
  stop();
});
syncTranscript();
