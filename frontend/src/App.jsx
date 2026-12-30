import { useEffect, useRef, useState } from "react";
import "./App.css";

const API_URL = (
  import.meta.env.VITE_API_URL || "http://127.0.0.1:8000"
).replace(/\/+$/, "");

const MAX_FILE_SIZE = 100 * 1024 * 1024;


// ================= SCORE CARD COMPONENT =================

function ScoreCard({ title, description, data }) {
  return (
    <div className="score-card">

      <h3>{title}</h3>

      <p className="muted">{description}</p>

      <div className="score-value">
        {data.score.toFixed(4)}
      </div>

      <div className="score-track">

        <div
          className={`score-fill ${data.flagged ? "danger" : "safe"}`}
          style={{ width: `${data.score * 100}%` }}
        />

        <div
          className="threshold-marker"
          style={{ left: `${data.threshold * 100}%` }}
        />

      </div>

      <div className="score-details">

        <span>
          Threshold: {data.threshold.toFixed(4)}
        </span>

        <span className={data.flagged ? "danger-text" : "safe-text"}>
          {data.flagged ? "Flagged" : "Not flagged"}
        </span>

      </div>

    </div>
  );
}


// ================= MAIN APPLICATION =================

function App() {

  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState("");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [backendStatus, setBackendStatus] = useState("checking");

  const fileInput = useRef(null);


  // ================= BACKEND HEALTH CHECK =================

  useEffect(() => {

    const controller = new AbortController();

    async function checkBackend() {

      try {

        const response = await fetch(`${API_URL}/health`, {
          signal: controller.signal
        });

        const data = await response.json();

        setBackendStatus(
          response.ok && data.model_loaded
            ? "online"
            : "offline"
        );

      } catch (err) {

        if (err.name !== "AbortError") {
          setBackendStatus("offline");
        }

      }

    }

    checkBackend();

    return () => controller.abort();

  }, []);


  // ================= CLEAN UP VIDEO PREVIEW =================

  useEffect(() => {

    return () => {

      if (preview) {
        URL.revokeObjectURL(preview);
      }

    };

  }, [preview]);


  // ================= FILE VALIDATION =================

  function handleFile(selectedFile) {

    if (!selectedFile || loading) return;

    setError("");
    setResult(null);
    setFile(null);
    setPreview("");

    if (!selectedFile.name.toLowerCase().endsWith(".mp4")) {

      setError("Please select an MP4 video.");
      return;

    }

    if (selectedFile.size === 0) {

      setError("The selected video is empty.");
      return;

    }

    if (selectedFile.size > MAX_FILE_SIZE) {

      setError("Maximum file size is 100 MB.");
      return;

    }

    setFile(selectedFile);

    setPreview(
      URL.createObjectURL(selectedFile)
    );

  }


  // ================= DRAG AND DROP =================

  function handleDrop(event) {

    event.preventDefault();

    if (!loading) {
      handleFile(event.dataTransfer.files[0]);
    }

  }


  // ================= PREDICTION REQUEST =================

  async function analyzeVideo() {

    if (!file || loading) return;

    setLoading(true);
    setError("");
    setResult(null);

    const formData = new FormData();

    formData.append("file", file);

    try {

      const response = await fetch(
        `${API_URL}/api/predict`,
        {
          method: "POST",
          body: formData
        }
      );

      setBackendStatus("online");

      const data = await response.json().catch(() => null);

      if (!response.ok) {

        throw new Error(
          typeof data?.detail === "string"
            ? data.detail
            : "Video analysis failed."
        );

      }

      if (!data || data.status !== "success") {
        throw new Error("Invalid prediction response.");
      }

      setResult(data);

    } catch (err) {

      if (err instanceof TypeError) {

        setBackendStatus("offline");

        setError(
          "Unable to connect to the backend. Make sure FastAPI is running."
        );

      } else {

        setError(err.message);

      }

    } finally {

      setLoading(false);

    }

  }


  // ================= USER INTERFACE =================

  return (

    <div className="app">

      <header className="navbar">

        <div className="brand">

          <div className="brand-icon">M</div>

          <span>Multimodal Deepfake Detection</span>

        </div>

        <div className={`status ${backendStatus}`}>

          <span className="status-dot" />

          {backendStatus === "online"
            ? "Backend online"
            : backendStatus === "checking"
            ? "Connecting..."
            : "Backend unavailable"}

        </div>

      </header>


      <main className="main-container">

        <section className="hero">

          <h1>Multimodal Deepfake Detection</h1>

          <p>
            Analyze video and audio for signs of digital
            manipulation using deep learning.
          </p>

        </section>


        <div className="workspace">

          {/* ================= UPLOAD PANEL ================= */}

          <section className="panel">

            <h2>Upload video</h2>

            <p className="muted">
              Select a video containing a visible face and audible speech.
            </p>

            <input
              type="file"
              accept=".mp4,video/mp4"
              ref={fileInput}
              hidden
              disabled={loading}
              onChange={(event) => {
                handleFile(event.target.files[0]);
                event.target.value = "";
              }}
            />

            <div
              className="upload-zone"
              onDragOver={(event) => event.preventDefault()}
              onDrop={handleDrop}
            >

              <div className="upload-icon">↑</div>

              <h3>Drag and drop your video</h3>

              <p className="muted">
                MP4 format · Maximum 100 MB
              </p>

              <button
                className="secondary-button"
                disabled={loading}
                onClick={() => fileInput.current.click()}
              >
                {file ? "Choose another video" : "Choose video"}
              </button>

            </div>


            {file && (

              <div className="selected-file">

                <strong>{file.name}</strong>

                <span>
                  {(file.size / (1024 * 1024)).toFixed(2)} MB
                </span>

              </div>

            )}


            {preview && (

              <video
                className="video-preview"
                src={preview}
                controls
                playsInline
                preload="metadata"
              />

            )}


            <button
              className="analyze-button"
              onClick={analyzeVideo}
              disabled={!file || loading}
            >

              {loading
                ? "Analyzing video..."
                : "Analyze video"}

            </button>


            {loading && (

              <div className="loading-message" role="status">

                <div className="spinner" />

                <div>

                  <strong>Processing your video</strong>

                  <p>
                    Extracting frames, processing audio
                    and running inference.
                  </p>

                </div>

              </div>

            )}


            {error && (

              <div className="error-message" role="alert">
                {error}
              </div>

            )}

            <p className="small-text">
              The detector analyzes up to the first six seconds.
              Uploaded videos are temporarily stored by the backend.
            </p>

          </section>


          {/* ================= RESULTS PANEL ================= */}

          <section className="panel">

            <h2>Analysis results</h2>


            {!result && (

              <div className="empty-result">

                <div className="empty-icon">◉</div>

                <h3>
                  {loading ? "Analysis in progress" : "No analysis yet"}
                </h3>

                <p>
                  {loading
                    ? "Please wait while the model processes your video."
                    : "Upload and analyze a video to view the results."}
                </p>

              </div>

            )}


            {result && (

              <div className="results" aria-live="polite">

                <div className={
                  `verdict ${
                    result.manipulation_detected
                      ? "verdict-danger"
                      : "verdict-safe"
                  }`
                }>

                  <span className="verdict-label">
                    Overall prediction
                  </span>

                  <h2>

                    {result.manipulation_detected
                      ? "Potential manipulation"
                      : "No manipulation flagged"}

                  </h2>

                  <p>
                    Decision rule: Visual OR Audio
                  </p>

                </div>


                <ScoreCard
                  title="Visual analysis"
                  description="ResNet18 CNN + LSTM"
                  data={result.visual}
                />


                <ScoreCard
                  title="Audio analysis"
                  description="Mel spectrogram + CNN"
                  data={result.audio}
                />


                <div className="quality-section">

                  <h3>Analysis quality</h3>

                  <div className="quality-grid">

                    <div className="quality-item">

                      <span>Valid faces</span>

                      <strong>
                        {result.quality.valid_faces}/
                        {result.quality.sampled_frames}
                      </strong>

                    </div>

                    <div className="quality-item">

                      <span>Audio duration</span>

                      <strong>
                        {result.quality.audio_duration_seconds.toFixed(2)}s
                      </strong>

                    </div>

                    <div className="quality-item">

                      <span>Model</span>

                      <strong>ResNet18</strong>

                    </div>

                  </div>

                </div>


                <div className="disclaimer">

                  <strong>Important</strong>

                  <p>{result.disclaimer}</p>

                </div>

              </div>

            )}

          </section>

        </div>


        {/* ================= MODEL INFORMATION ================= */}

        <section className="model-section">

          <h2>How the model works</h2>

          <div className="model-grid">

            <article>

              <h3>Visual detection</h3>

              <p>
                Extracts 16 facial frames and uses ResNet18
                and LSTM to analyze spatial and temporal features.
              </p>

            </article>

            <article>

              <h3>Audio detection</h3>

              <p>
                Converts speech audio into a Mel spectrogram
                and uses a CNN to detect potential abnormalities.
              </p>

            </article>

            <article>

              <h3>Multimodal decision</h3>

              <p>
                Flags potential manipulation when either
                modality exceeds its selected threshold.
              </p>

            </article>

          </div>

        </section>

      </main>


      <footer>

        Multimodal Deepfake Detection · Developed by Anup Ramteke

        <a
          href="https://github.com/anupramteke06/Multimodal-Deepfake-Detection"
          target="_blank"
          rel="noopener noreferrer"
        >
          GitHub Repository ↗
        </a>

      </footer>

    </div>

  );

}

export default App;