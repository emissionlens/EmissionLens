// Connects the frontend to the FastAPI prediction backend.
// Handles frontend functionality and communication with the FastAPI backend.
// Collects user inputs, sends HTTP requests to the POST /predict endpoint,
// receives prediction responses, and updates the HTML page.

// Main functions:
// loadSample(): Automatically fills the form with sample measurements.
// predictCO(): Sends measurements to the backend and displays the prediction.
// showError(): Displays input validation or backend error messages.

const features = [
    "AT", "AP", "AH", "AFDP", "GTEP",
    "TIT", "TAT", "TEY", "CDP"
];

const form = document.getElementById("prediction-form");
const loadSampleBtn = document.getElementById("load-sample-btn");
const predictBtn = document.getElementById("predict-btn");
const errorMessage = document.getElementById("error-message");
const resultBox = document.getElementById("result-box");
const resultPlaceholder = document.getElementById("result-placeholder");
const predictionValue = document.getElementById("prediction-value");
const modelVersion = document.getElementById("model-version");


// Display an error to the user.
function showError(message) {
    errorMessage.textContent = message;
    errorMessage.hidden = false;
}


// Fill the form with sample measurements.
function loadSample() {
    errorMessage.hidden = true;

    try {
        const sample = JSON.parse(
            document.getElementById("sample-data").textContent
        );

        features.forEach(feature => {
            document.getElementById(feature).value = sample[feature];
        });
    } catch {
        showError("Sample measurements are unavailable.");
    }
}


// Send measurements to the backend and display the prediction.
async function predictCO(event) {
    event.preventDefault();

    errorMessage.hidden = true;
    resultBox.hidden = true;
    resultPlaceholder.hidden = false;

    const measurements = {};

    // Collect the nine numerical measurements.
    for (const feature of features) {
        const input = document.getElementById(feature);

        if (input.value.trim() === "" ||
            !Number.isFinite(input.valueAsNumber)) {
            showError(`Please enter a valid number for ${feature}.`);
            return;
        }

        measurements[feature] = input.valueAsNumber;
    }

    predictBtn.disabled = true;
    predictBtn.textContent = "Predicting...";

    try {
        // Send a POST request to the FastAPI backend.
        const response = await fetch("/predict", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify(measurements)
        });

        const data = await response.json();

        // Handle backend validation and prediction errors.
        if (!response.ok) {
            if (Array.isArray(data.detail)) {
                const messages = data.detail.map(error => {
                    const field = error.loc.slice(1).join(".");
                    return `${field}: ${error.msg}`;
                });

                showError(messages.join("\n"));
            } else {
                showError(
                    typeof data.detail === "string"
                        ? data.detail
                        : "Prediction failed."
                );
            }

            return;
        }

        // Display the prediction and loaded model version.
        predictionValue.textContent =
            `${data.co_mg_m3.toFixed(2)} ${data.unit}`;

        modelVersion.textContent =
            `Model version: ${data.model_version}`;

        resultPlaceholder.hidden = true;
        resultBox.hidden = false;

    } catch {
        showError("Unable to communicate with the backend.");
    } finally {
        predictBtn.disabled = false;
        predictBtn.textContent = "Predict CO";
    }
}


// Connect the buttons to their functions.
loadSampleBtn.addEventListener("click", loadSample);
form.addEventListener("submit", predictCO);
