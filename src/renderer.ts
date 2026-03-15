import "./index.css"
import * as tf from "@tensorflow/tfjs"
import * as mobilenet from "@tensorflow-models/mobilenet"
import * as knnClassifier from "@tensorflow-models/knn-classifier"

// ── DOM Refs ──────────────────────────────────────────
const classListEl     = document.getElementById("class-list")!
const addClassBtn     = document.getElementById("add-class")!
const trainBtn        = document.getElementById("train-btn")! as HTMLButtonElement
const trainStatus     = document.getElementById("train-status")!
const advancedToggle  = document.getElementById("advanced-toggle")!
const advancedPanel   = document.getElementById("advanced-panel")!
const epochSlider     = document.getElementById("epoch-slider")! as HTMLInputElement
const epochVal        = document.getElementById("epoch-val")!
const batchSlider     = document.getElementById("batch-slider")! as HTMLInputElement
const batchVal        = document.getElementById("batch-val")!
const previewPH       = document.getElementById("preview-placeholder")!
const previewLive     = document.getElementById("preview-live")!
const predWebcam      = document.getElementById("prediction-webcam")! as HTMLVideoElement
const predBarsEl      = document.getElementById("prediction-bars")!
const statusText      = document.getElementById("status-text")!
const statusDot       = document.querySelector(".status-dot")!
const exportBtn       = document.getElementById("export-btn")! as HTMLButtonElement

const modal           = document.getElementById("webcam-modal")!
const modalClassname  = document.getElementById("modal-class-name")!
const modalWebcam     = document.getElementById("modal-webcam")! as HTMLVideoElement
const modalCapture    = document.getElementById("modal-capture")! as HTMLButtonElement
const modalClose      = document.getElementById("modal-close")!

// ── Hidden canvas for snapshots ────────────────────────
const snapCanvas  = document.createElement("canvas")
snapCanvas.width  = 224
snapCanvas.height = 224
const snapCtx = snapCanvas.getContext("2d")!

// ── Model & classifier ────────────────────────────────
let net: mobilenet.MobileNet
const classifier = knnClassifier.create()

interface MLClass {
  id: number
  name: string
  samples: string[]
  count: number
}

let classes: MLClass[] = []
let nextId = 1
let isPredicting = false
let activeClassId = -1
let captureInterval: ReturnType<typeof setInterval> | null = null
let isHolding = false

// ── Webcam ───────────────────────────────────────────
async function startWebcam(videoEl: HTMLVideoElement): Promise<MediaStream> {
  const stream = await navigator.mediaDevices.getUserMedia({ video: true })
  videoEl.srcObject = stream
  await new Promise(r => (videoEl.onloadedmetadata = r))
  return stream
}

// ── Init ─────────────────────────────────────────────
async function init() {
  statusDot.classList.add("loading")
  statusText.innerText = "Loading AI model..."
  net = await mobilenet.load()
  await startWebcam(predWebcam)
  statusDot.classList.remove("loading")
  statusDot.classList.add("ready")
  statusText.innerText = "Model ready"
  addNewClass("Class 1")
  addNewClass("Class 2")
  updateTrainStatus()
}

// ── Class Cards ───────────────────────────────────────
function addNewClass(name = `Class ${nextId}`) {
  const cls: MLClass = { id: nextId++, name, samples: [], count: 0 }
  classes.push(cls)
  renderCard(cls)
  updateTrainStatus()
  updatePredBars()
}

function renderCard(cls: MLClass) {
  const existing = document.querySelector(`[data-class-id="${cls.id}"]`)
  if (existing) existing.remove()

  const card = document.createElement("div")
  card.className = "class-card"
  card.dataset.classId = cls.id.toString()

  card.innerHTML = `
    <div class="class-card-header">
      <input class="class-name-input" value="${cls.name}" type="text">
      <div class="class-actions">
        <span class="sample-count-inline" style="font-size:12px;color:#5f6368;">${cls.count} samples</span>
        <button class="class-delete-btn" title="Delete class">✕</button>
      </div>
    </div>
    <div class="class-body">
      <div class="sample-count-label">
        ${cls.count === 0 ? "Add Image Samples:" : `${cls.count} Image Samples`}
      </div>
      <div class="thumbnails-row" id="thumbs-${cls.id}">
        ${cls.samples.map(s => `<img class="thumb" src="${s}">`).join("")}
        ${cls.count === 0 ? `<span class="no-samples-hint">No samples yet</span>` : ""}
      </div>
      <div class="capture-row">
        <button class="capture-source-btn webcam-btn">
          <svg width="18" height="18" viewBox="0 0 24 24" fill="#1a73e8"><path d="M17 10.5V7a1 1 0 0 0-1-1H4a1 1 0 0 0-1 1v10a1 1 0 0 0 1 1h12a1 1 0 0 0 1-1v-3.5l4 4v-11l-4 4z"/></svg>
          Webcam
        </button>
      </div>
    </div>
  `

  const nameInput = card.querySelector(".class-name-input") as HTMLInputElement
  nameInput.onchange = () => {
    cls.name = nameInput.value
    renderCard(cls)
    updatePredBars()
  }

  ;(card.querySelector(".class-delete-btn") as HTMLButtonElement).onclick = () => {
    if (classes.length <= 1) return alert("You need at least 1 class.")
    classes = classes.filter(c => c.id !== cls.id)
    try { classifier.clearClass(cls.id.toString()) } catch { /* ignore */ }
    card.remove()
    updateTrainStatus()
    updatePredBars()
  }

  ;(card.querySelector(".webcam-btn") as HTMLButtonElement).onclick = () => openModal(cls.id)

  classListEl.insertBefore(card, classListEl.lastElementChild)
}

function refreshCard(cls: MLClass) {
  const thumbs = document.getElementById(`thumbs-${cls.id}`)
  if (!thumbs) return
  thumbs.innerHTML = cls.samples.map(s => `<img class="thumb" src="${s}">`).join("")
  const label = thumbs.previousElementSibling as HTMLElement
  if (label) label.innerText = cls.count === 0 ? "Add Image Samples:" : `${cls.count} Image Samples`
  const ci = document.querySelector(`[data-class-id="${cls.id}"] .sample-count-inline`) as HTMLElement
  if (ci) ci.innerText = `${cls.count} samples`
}

// ── Modal ─────────────────────────────────────────────
function openModal(classId: number) {
  const cls = classes.find(c => c.id === classId)!
  activeClassId = classId
  modalClassname.innerText = cls.name
  modal.classList.remove("hidden")
  startWebcam(modalWebcam).catch(console.error)
}

function closeModal() {
  modal.classList.add("hidden")
  if (modalWebcam.srcObject) {
    (modalWebcam.srcObject as MediaStream).getTracks().forEach(t => t.stop())
    modalWebcam.srcObject = null
  }
  stopCapture()
  isHolding = false
  activeClassId = -1
  modalCapture.innerText = "Hold to Capture"
  modalCapture.classList.remove("recording")
}

modalClose.onclick = closeModal

// ── Capture Logic ────────────────────────────────────
async function captureOne() {
  if (activeClassId < 0 || !net) return
  const cls = classes.find(c => c.id === activeClassId)
  if (!cls) return

  snapCtx.drawImage(modalWebcam, 0, 0, 224, 224)
  const dataUrl = snapCanvas.toDataURL("image/jpeg", 0.7)

  const imgTensor = tf.browser.fromPixels(modalWebcam)
  const activation = net.infer(imgTensor, true)
  classifier.addExample(activation, cls.id.toString())
  imgTensor.dispose()

  cls.count++
  cls.samples.unshift(dataUrl)
  if (cls.samples.length > 12) cls.samples.pop()

  refreshCard(cls)
  updateTrainStatus()
}

// Click = 5 burst; Hold = continuous
modalCapture.onmousedown = async () => {
  isHolding = true
  modalCapture.innerText = "Capturing..."
  modalCapture.classList.add("recording")

  setTimeout(() => {
    if (isHolding) {
      captureInterval = setInterval(captureOne, 150)
    }
  }, 300)
}

modalCapture.onmouseup = async () => {
  if (!isHolding) return
  isHolding = false

  if (captureInterval) {
    stopCapture()
  } else {
    // Burst of 5
    for (let i = 0; i < 5; i++) {
      await captureOne()
      await new Promise(r => setTimeout(r, 100))
    }
  }

  modalCapture.innerText = "Hold to Capture"
  modalCapture.classList.remove("recording")
}

modalCapture.onmouseleave = () => {
  if (isHolding) {
    isHolding = false
    stopCapture()
    modalCapture.innerText = "Hold to Capture"
    modalCapture.classList.remove("recording")
  }
}

function stopCapture() {
  if (captureInterval) {
    clearInterval(captureInterval)
    captureInterval = null
  }
}

// ── Training Status ───────────────────────────────────
function updateTrainStatus() {
  const ready = classes.filter(c => c.count > 0)
  if (ready.length >= 2) {
    trainBtn.disabled = false
    trainStatus.innerText = "Click Train to start the model."
  } else {
    trainBtn.disabled = true
    trainStatus.innerText = `Need samples in at least 2 classes (${ready.length}/2 ready).`
  }
}

function updatePredBars() {
  predBarsEl.innerHTML = classes.map(cls => `
    <div class="prediction-bar-row" id="bar-${cls.id}">
      <span class="bar-label">${cls.name}</span>
      <div class="bar-track"><div class="bar-fill" id="fill-${cls.id}"></div></div>
      <span class="bar-pct" id="pct-${cls.id}">0%</span>
    </div>
  `).join("")
}

async function startPredicting() {
  isPredicting = true
  previewPH.classList.add("hidden")
  previewLive.classList.remove("hidden")
  exportBtn.disabled = false
  updatePredBars()
  statusText.innerText = "Predicting..."

  while (isPredicting) {
    if (classifier.getNumClasses() > 0 && predWebcam.readyState >= 2) {
      const img = tf.browser.fromPixels(predWebcam)
      const act  = net.infer(img, true)
      const res  = await classifier.predictClass(act)
      img.dispose()

      Object.entries(res.confidences).forEach(([id, conf]) => {
        const fill = document.getElementById(`fill-${id}`)
        const pct  = document.getElementById(`pct-${id}`)
        if (fill) fill.style.width = (conf * 100).toFixed(0) + "%"
        if (pct)  pct.innerText   = (conf * 100).toFixed(0) + "%"
      })
    }
    await tf.nextFrame()
  }
}

// ── Events ────────────────────────────────────────────
trainBtn.onclick = async () => {
  trainBtn.innerText = "Training..."
  trainBtn.disabled  = true
  trainStatus.innerText = "Running inference..."
  await startPredicting()
}

advancedToggle.onclick = () => advancedPanel.classList.toggle("hidden")
epochSlider.oninput = () => (epochVal.innerText = epochSlider.value)
batchSlider.oninput = () => (batchVal.innerText = batchSlider.value)
addClassBtn.onclick = () => addNewClass()

init()
