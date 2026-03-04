import "./index.css"

import * as tf from "@tensorflow/tfjs"
import * as mobilenet from "@tensorflow-models/mobilenet"
import * as knnClassifier from "@tensorflow-models/knn-classifier"

const video = document.getElementById("webcam") as HTMLVideoElement

const captureA = document.getElementById("captureA") as HTMLButtonElement
const captureB = document.getElementById("captureB") as HTMLButtonElement
const startBtn = document.getElementById("start") as HTMLButtonElement
const resetBtn = document.getElementById("reset") as HTMLButtonElement
const prediction = document.getElementById("prediction") as HTMLHeadingElement

let net: mobilenet.MobileNet
const classifier = knnClassifier.create()

/* ---------------- Webcam ---------------- */

async function setupWebcam() {

  const stream = await navigator.mediaDevices.getUserMedia({
    video: true
  })

  video.srcObject = stream
  await video.play()

}

/* ---------------- Load Model ---------------- */

async function loadModel() {

  net = await mobilenet.load()

  console.log("MobileNet loaded")

}

/* ---------------- Init App ---------------- */

async function init() {

  captureA.disabled = true
  captureB.disabled = true

  await setupWebcam()
  await loadModel()

  captureA.disabled = false
  captureB.disabled = false

}

init()

/* ---------------- Capture Images ---------------- */

function capture(label: string) {

  if (!net) return

  const img = tf.browser.fromPixels(video)

  const activation = net.infer(img, true)

  classifier.addExample(activation, label)

  img.dispose()

  console.log("Added example for", label)

}

captureA.onclick = () => capture("Class A")
captureB.onclick = () => capture("Class B")

/* ---------------- Prediction Loop ---------------- */

async function predict() {

  while (true) {

    if (classifier.getNumClasses() > 0) {

      const img = tf.browser.fromPixels(video)

      const activation = net.infer(img, true)

      const result = await classifier.predictClass(activation)

      prediction.innerText = "Prediction: " + result.label

      img.dispose()

    }

    await tf.nextFrame()

  }

}

startBtn.onclick = () => predict()

/* ---------------- Reset ---------------- */

resetBtn.onclick = () => {

  classifier.clearAllClasses()

  prediction.innerText = "Prediction: -"

}
