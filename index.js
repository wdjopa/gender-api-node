// index.js

const express = require("express");
const tf = require("@tensorflow/tfjs-node");
const fs = require("fs");
const csv = require("csv-parser");

const app = express();
app.use(express.json());

const MODEL_PATH = "file://./model";
const DATASET_PATH = "./name_gender_dataset.csv";
const MAX_NAME_LENGTH = 20;

let model;
let charIndex = {};
let indexChar = {};

// Fonction pour créer le dictionnaire de caractères
function createCharDict(names) {
  const chars = new Set();
  names.forEach((name) => {
    name.split("").forEach((char) => chars.add(char));
  });
  const sortedChars = Array.from(chars).sort();
  sortedChars.forEach((char, idx) => {
    charIndex[char] = idx + 1; // 0 est réservé pour le padding
    indexChar[idx + 1] = char;
  });
}

// Fonction pour convertir un prénom en séquence d'indices
function nameToSequence(name) {
  const seq = name
    .toLowerCase()
    .split("")
    .map((char) => charIndex[char] || 0);
  while (seq.length < MAX_NAME_LENGTH) {
    seq.push(0);
  }
  return seq.slice(0, MAX_NAME_LENGTH);
}

// Chargement et prétraitement du jeu de données
function loadDataset() {
  return new Promise((resolve, reject) => {
    const names = [];
    const labels = [];
    fs.createReadStream(DATASET_PATH)
      .pipe(csv())
      .on("data", (row) => {
        const name = row[Object.keys(row)[0]].trim().toLowerCase();
        const gender = row[Object.keys(row)[1]].trim().toLowerCase();
        if (name && (gender === "m" || gender === "f")) {
          names.push(name);
          labels.push(gender === "f" ? 1 : 0);
        }
      })
      .on("end", () => {
        createCharDict(names);
        const sequences = names.map((name) => nameToSequence(name));
        resolve({ sequences, labels });
      })
      .on("error", reject);
  });
}

// Construction et entraînement du modèle
async function trainModel(sequences, labels) {
  const xs = tf.tensor2d(sequences);
  const ys = tf.tensor2d(labels.map((label) => [label]));

  const vocabSize = Object.keys(charIndex).length + 1;

  const model = tf.sequential();
  model.add(
    tf.layers.embedding({
      inputDim: vocabSize,
      outputDim: 16,
      inputLength: MAX_NAME_LENGTH,
    })
  );
  model.add(tf.layers.lstm({ units: 32 }));
  model.add(tf.layers.dense({ units: 1, activation: "sigmoid" }));

  model.compile({
    optimizer: "adam",
    loss: "binaryCrossentropy",
    metrics: ["accuracy"],
  });

  await model.fit(xs, ys, {
    epochs: 10,
    batchSize: 32,
    validationSplit: 0.1,
    callbacks: {
      onEpochEnd: async (epoch, logs) => {
        console.log(
          `Epoch ${epoch + 1}: loss = ${logs.loss.toFixed(
            4
          )}, accuracy = ${logs.acc.toFixed(4)}`
        );
      },
    },
  });

  await model.save(MODEL_PATH);
  return model;
}

// Initialisation de l'application
async function init() {
  if (fs.existsSync("./model/model.json")) {
    model = await tf.loadLayersModel(`${MODEL_PATH}/model.json`);
    console.log("Modèle chargé depuis le disque.");
  } else {
    const { sequences, labels } = await loadDataset();
    model = await trainModel(sequences, labels);
    console.log("Modèle entraîné et sauvegardé.");
  }
}

app.post("/predict", async (req, res) => {
  const { name } = req.body;
  if (!name) {
    return res.status(400).json({ error: "Le prénom est requis." });
  }

  const sequence = nameToSequence(name);
  const input = tf.tensor2d([sequence]);
  const prediction = model.predict(input);
  const probability = (await prediction.data())[0];
  const gender = probability > 0.5 ? "female" : "male";

  res.json({
    name,
    gender,
    confidence: parseFloat(
      (probability > 0.5 ? probability : 1 - probability).toFixed(2)
    ),
  });
});

init().then(() => {
  app.listen(3120, () => {
    console.log(
      "API de prédiction de genre en cours d'exécution sur http://localhost:3120"
    );
  });
});
