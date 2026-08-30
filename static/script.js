/* ==========================================================================
   Email Spam Detector - frontend logic
   Plain JavaScript. No libraries.
   ========================================================================== */

// Grab the elements we need once, up front.
const messageInput = document.getElementById("message");
const checkBtn = document.getElementById("checkBtn");
const resultBox = document.getElementById("result");
const resultTitle = document.getElementById("resultTitle");
const resultText = document.getElementById("resultText");

/**
 * Show the result box in one of four states.
 * state is "spam", "ham", "error" or "loading".
 */
function showResult(state, title, text) {
  // Reset any state class left over from the previous run.
  resultBox.className = "result is-" + state;
  resultTitle.textContent = title;
  resultText.textContent = text;
  resultBox.hidden = false;
}

/**
 * Read the textarea, send it to the backend, and display the answer.
 */
async function checkForSpam() {
  const message = messageInput.value;

  // --- 1. Validate before bothering the server --------------------------
  if (!message.trim()) {
    showResult("error", "Nothing to check", "Please enter or paste a message first.");
    messageInput.focus();
    return;
  }

  // --- 2. Loading state: disable the button so it cannot be double-clicked
  checkBtn.disabled = true;
  checkBtn.textContent = "Checking...";
  showResult("loading", "Checking...", "Analysing your message.");

  try {
    // --- 3. Send the message to Flask -----------------------------------
    // fetch() sends the request in the background, so the page never reloads.
    const response = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: message }),
    });

    // --- 4. Parse the JSON reply ----------------------------------------
    // Wrapped separately: if the server returned HTML (e.g. a crash page),
    // response.json() throws, and we want a friendly message for that.
    let data;
    try {
      data = await response.json();
    } catch (parseError) {
      showResult("error", "Unexpected response", "The server sent something we could not read. Please try again.");
      return;
    }

    // Backend reported a problem (400 empty input, 500 prediction failure...).
    if (!response.ok) {
      showResult("error", "Could not check message", data.error || "Something went wrong on the server.");
      return;
    }

    // Response was OK but did not contain a prediction.
    if (!data || typeof data.prediction !== "string") {
      showResult("error", "Unexpected response", "The server did not return a prediction.");
      return;
    }

    // --- 5. Display the prediction --------------------------------------
    // Confidence is optional, so only add it when the backend sent it.
    let detail;
    if (typeof data.confidence === "number") {
      const percent = Math.round(data.confidence * 100);
      detail = " (model confidence: " + percent + "%)";
    } else {
      detail = "";
    }

    if (data.prediction === "Spam") {
      showResult("spam", "\u26A0 Spam Detected", "This message appears to be spam." + detail);
    } else {
      showResult("ham", "\u2713 Not Spam", "This message appears to be legitimate." + detail);
    }

  } catch (networkError) {
    // fetch() itself failed: server not running, connection dropped, offline.
    showResult("error", "Connection problem", "Could not reach the server. Check that the app is running and try again.");

  } finally {
    // --- 6. Always re-enable the button, success or failure --------------
    checkBtn.disabled = false;
    checkBtn.textContent = "Check for Spam";
  }
}

// Run the check when the button is clicked.
checkBtn.addEventListener("click", checkForSpam);

// Handy shortcut: Ctrl+Enter (or Cmd+Enter) inside the textarea also submits.
messageInput.addEventListener("keydown", function (event) {
  if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
    checkForSpam();
  }
});
