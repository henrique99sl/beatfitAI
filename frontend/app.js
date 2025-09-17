// frontend/app.js
const BACKEND = "http://localhost:5050";
const socket = io(BACKEND);

const startBtn = document.getElementById("startBtn");
const stopBtn = document.getElementById("stopBtn");
const fileInput = document.getElementById("fileInput");
const audioPlayer = document.getElementById("audioPlayer");
const bpmEl = document.getElementById("bpm");
const rmsEl = document.getElementById("rms");
const patternEl = document.getElementById("pattern");
const logEl = document.getElementById("log");
const downloadBtn = document.getElementById("downloadMidi");

let mediaRecorder = null;

function log(msg){
  const p = document.createElement("div");
  p.textContent = msg;
  logEl.prepend(p);
}

// socket handlers
socket.on("connect", ()=> log("[socket] connected"));
socket.on("disconnect", ()=> log("[socket] disconnected"));
socket.on("analysis", (data)=> {
  bpmEl.textContent = Math.round(data.bpm);
  rmsEl.textContent = data.rms.toFixed(4);
  patternEl.textContent = data.pattern;
  log(`[analysis] bpm=${data.bpm} rms=${data.rms} pattern=${data.pattern}`);
});
socket.on("midi_generated", (data)=> {
  log("[midi] generated");
  const b64 = data.midi_b64;
  const byteChars = atob(b64);
  const byteNumbers = new Array(byteChars.length);
  for (let i = 0; i < byteChars.length; i++) {
    byteNumbers[i] = byteChars.charCodeAt(i);
  }
  const byteArray = new Uint8Array(byteNumbers);
  const blob = new Blob([byteArray], { type: 'audio/midi' });
  const url = URL.createObjectURL(blob);

  downloadBtn.style.display = "inline-block";
  downloadBtn.onclick = () => {
    const a = document.createElement("a");
    a.href = url;
    a.download = "beatfit_generated.mid";
    a.click();
  };
});

// audio recording
startBtn.onclick = async () => {
  const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  audioPlayer.srcObject = stream;
  audioPlayer.play().catch(()=>{});
  mediaRecorder = new MediaRecorder(stream, { mimeType: 'audio/webm' });
  mediaRecorder.ondataavailable = async (e) => {
    if (!e.data || e.data.size === 0) return;
    const arrayBuffer = await e.data.arrayBuffer();
    // convert to base64
    const bytes = new Uint8Array(arrayBuffer);
    let binary = '';
    const chunkSize = 0x8000;
    for (let i = 0; i < bytes.length; i += chunkSize) {
      binary += String.fromCharCode.apply(null, Array.from(bytes.slice(i, i+chunkSize)));
    }
    const b64 = btoa(binary);
    socket.emit("audio_chunk", { data: b64 });
  };
  mediaRecorder.start(600); // send chunks ~600ms
  startBtn.disabled = true;
  stopBtn.disabled = false;
  log("Microphone recording started");
};

stopBtn.onclick = () => {
  if (mediaRecorder) mediaRecorder.stop();
  startBtn.disabled = false;
  stopBtn.disabled = true;
  log("Microphone recording stopped");
};

// upload file
fileInput.onchange = async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  // show preview
  const url = URL.createObjectURL(file);
  audioPlayer.src = url;
  audioPlayer.play().catch(()=>{});
  // read file and send base64
  const arr = await file.arrayBuffer();
  const bytes = new Uint8Array(arr);
  let binary = '';
  const chunkSize = 0x8000;
  for (let i = 0; i < bytes.length; i += chunkSize) {
    binary += String.fromCharCode.apply(null, Array.from(bytes.slice(i, i+chunkSize)));
  }
  const b64 = btoa(binary);
  socket.emit("audio_chunk", { data: b64 });
  log(`Uploaded file sent (${file.name})`);
};
