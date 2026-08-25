import React, { useRef, useState, useEffect, useCallback } from "react";

const API_URL = "http://localhost:5000/predict";

function dataUrlToBlob(dataUrl) {
  const [meta, base64] = dataUrl.split(",");
  const mime = meta.match(/:(.*?);/)[1];
  const binary = atob(base64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
  return new Blob([bytes], { type: mime });
}

function playAlertTone() {
  try {
    const ctx = new (window.AudioContext || window.webkitAudioContext)();
    const now = ctx.currentTime;
    [0, 0.16].forEach((offset) => {
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = "square";
      osc.frequency.value = 880;
      gain.gain.setValueAtTime(0.0001, now + offset);
      gain.gain.exponentialRampToValueAtTime(0.08, now + offset + 0.01);
      gain.gain.exponentialRampToValueAtTime(0.0001, now + offset + 0.13);
      osc.connect(gain).connect(ctx.destination);
      osc.start(now + offset);
      osc.stop(now + offset + 0.14);
    });
    setTimeout(() => ctx.close(), 500);
  } catch (e) {
    // Web Audio unavailable — fail silently, visual flash still fires
  }
}

const STATUS_META = {
  IDLE: { label: "Ready", color: "#5C6B66", bg: "#EEF1EF", ring: "#C7D0CC" },
  SCANNING: { label: "Scanning", color: "#1F6FEB", bg: "#E8F0FE", ring: "#1F6FEB" },
  MASK: { label: "Cleared", color: "#0E8F5F", bg: "#E5F5EE", ring: "#0E8F5F" },
  NO_MASK: { label: "Flagged", color: "#C4351C", bg: "#FBEAE6", ring: "#C4351C" },
  UNCERTAIN: { label: "Needs review", color: "#6B4FBB", bg: "#EFEAFA", ring: "#6B4FBB" },
  NO_FACE: { label: "No subject", color: "#8A968F", bg: "#F1F3F1", ring: "#B7C0BB" },
  ERROR: { label: "Fault", color: "#C4351C", bg: "#FBEAE6", ring: "#C4351C" },
};

export default function FaceMaskDetection() {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const streamRef = useRef(null);
  const fileInputRef = useRef(null);
  const scanCountRef = useRef(0);
  const runScanRef = useRef(() => {});

  const [armed, setArmed] = useState(false);
  const [scanning, setScanning] = useState(false);
  const [statusKey, setStatusKey] = useState("IDLE");
  const [detail, setDetail] = useState("Arm the camera or upload a photo to begin.");
  const [cameraError, setCameraError] = useState("");
  const [log, setLog] = useState([]);
  const [stillFrame, setStillFrame] = useState(null);
  const [faces, setFaces] = useState([]);

  const [settingsOpen, setSettingsOpen] = useState(false);
  const [confidenceThreshold, setConfidenceThreshold] = useState(0.65);
  const [scanInterval, setScanInterval] = useState(4);
  const [soundEnabled, setSoundEnabled] = useState(true);
  const [autoScan, setAutoScan] = useState(false);
  const [alertFlash, setAlertFlash] = useState(false);

  const stopStream = useCallback(() => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
  }, []);

  useEffect(() => () => stopStream(), [stopStream]);

  const armCamera = async () => {
    setCameraError("");
    setStillFrame(null);
    setFaces([]);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" },
        audio: false,
      });
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }
      setArmed(true);
      setStatusKey("IDLE");
      setDetail("Camera ready. Center faces in frame and scan.");
    } catch (err) {
      setCameraError("Camera unavailable — allow access, or upload a photo instead.");
    }
  };

  const disarmCamera = () => {
    stopStream();
    setArmed(false);
    setAutoScan(false);
    setFaces([]);
    setStatusKey("IDLE");
    setDetail("Camera turned off.");
  };

  const captureFrameDataUrl = () => {
    const video = videoRef.current;
    const canvas = canvasRef.current;
    if (!video || !canvas || video.videoWidth === 0) return null;
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    return canvas.toDataURL("image/jpeg", 0.85);
  };

  const handleFileUpload = (e) => {
    const file = e.target.files && e.target.files[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      setStillFrame(reader.result);
      setArmed(false);
      setAutoScan(false);
      setFaces([]);
      stopStream();
      setStatusKey("IDLE");
      setDetail("Photo loaded. Ready to scan.");
    };
    reader.readAsDataURL(file);
  };

  const triggerAlert = () => {
    setAlertFlash(true);
    if (soundEnabled) playAlertTone();
    setTimeout(() => setAlertFlash(false), 900);
  };

  const runScan = async () => {
    if (scanning) return;
    let dataUrl = stillFrame || captureFrameDataUrl();
    if (!dataUrl) {
      setDetail("No image available. Arm the camera or upload a photo.");
      return;
    }

    setScanning(true);
    setStatusKey("SCANNING");
    setDetail("Reading the frame…");

    try {
      const blob = dataUrlToBlob(dataUrl);
      const formData = new FormData();
      formData.append("image", blob, "frame.jpg");
      formData.append("confidence_threshold", String(confidenceThreshold));

      const response = await fetch(API_URL, { method: "POST", body: formData });
      if (!response.ok) throw new Error(`Server responded ${response.status}`);

      // Expected JSON shape from the Flask endpoint:
      // {
      //   "faces": [{ "box": {x,y,w,h} (0-1 fractions), "status", "confidence", "detail" }, ...],
      //   "summary": { "status", "detail" }
      // }
      const parsed = await response.json();
      const facesList = Array.isArray(parsed.faces) ? parsed.faces : [];
      const summary = parsed.summary || {};
      const status = STATUS_META[summary.status] ? summary.status : "ERROR";
      const flaggedInScan = facesList.filter((f) => f.status === "NO_MASK").length;
      const detailText =
        summary.detail ||
        (facesList.length > 0
          ? `${facesList.length} face(s) scanned, ${flaggedInScan} flagged.`
          : "No detail returned.");

      setFaces(facesList);
      setStatusKey(status);
      setDetail(detailText);

      if (status === "NO_MASK") triggerAlert();

      scanCountRef.current += 1;
      setLog((prev) => [
        {
          id: scanCountRef.current,
          status,
          detail: detailText,
          facesCount: facesList.length,
          flaggedCount: flaggedInScan,
          time: new Date().toLocaleTimeString([], { hour12: false }),
          timestamp: new Date().toISOString(),
        },
        ...prev,
      ]);
    } catch (err) {
      setStatusKey("ERROR");
      setDetail(
        "Couldn't reach the model server. Make sure the Flask backend is running on localhost:5000."
      );
    } finally {
      setScanning(false);
    }
  };

  useEffect(() => {
    runScanRef.current = runScan;
  });

  // Auto-scan loop — only while the live camera is armed
  useEffect(() => {
    if (!autoScan || !armed) return;
    const id = setInterval(() => runScanRef.current(), scanInterval * 1000);
    return () => clearInterval(id);
  }, [autoScan, armed, scanInterval]);

  const clearLog = () => {
    setLog([]);
    scanCountRef.current = 0;
  };

  const exportLog = () => {
    if (log.length === 0) return;
    const header = "id,status,label,faces_scanned,flagged,detail,time,timestamp";
    const rows = log.map((e) => {
      const label = STATUS_META[e.status]?.label || e.status;
      const escape = (v) => `"${String(v).replace(/"/g, '""')}"`;
      return [
        e.id,
        e.status,
        label,
        e.facesCount ?? "",
        e.flaggedCount ?? "",
        escape(e.detail),
        e.time,
        e.timestamp,
      ].join(",");
    });
    const csv = [header, ...rows].join("\n");
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `mask-check-log-${new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-")}.csv`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  };

  const meta = STATUS_META[statusKey];
  const totalScans = log.length;
  const clearedCount = log.filter((e) => e.status === "MASK").length;
  const flaggedCount = log.filter((e) => e.status === "NO_MASK").length;
  const complianceRate = totalScans > 0 ? Math.round((clearedCount / totalScans) * 100) : null;
  const visibleLog = log.slice(0, 8);

  return (
    <div
      style={{
        fontFamily: "'Inter', sans-serif",
        background: "#F3F5F4",
        color: "#16211D",
        minHeight: "100vh",
        display: "flex",
        justifyContent: "center",
      }}
    >
      <style>{`
        @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=IBM+Plex+Mono:wght@400;500&family=Inter:wght@400;500;600&display=swap');
        * { box-sizing: border-box; }
        .fmd-btn {
          font-family: 'Inter', sans-serif;
          font-size: 13.5px;
          font-weight: 600;
          padding: 12px 22px;
          border-radius: 999px;
          border: 1.5px solid #16211D;
          background: transparent;
          color: #16211D;
          cursor: pointer;
          transition: all 0.15s ease;
        }
        .fmd-btn:hover:not(:disabled) { background: #16211D; color: #F3F5F4; }
        .fmd-btn:active:not(:disabled) { transform: scale(0.97); }
        .fmd-btn:disabled { opacity: 0.35; cursor: not-allowed; }
        .fmd-btn-primary { background: #16211D; color: #F3F5F4; }
        .fmd-btn-primary:hover:not(:disabled) { background: #2B3A33; border-color: #2B3A33; }
        .fmd-btn-active { background: #1F6FEB; border-color: #1F6FEB; color: #FFFFFF; }
        .fmd-btn-active:hover:not(:disabled) { background: #1656BD; border-color: #1656BD; }
        .fmd-icon-btn {
          width: 38px; height: 38px; border-radius: 50%;
          border: 1.5px solid #DEE3E0; background: #FFFFFF;
          display: flex; align-items: center; justify-content: center;
          cursor: pointer; font-size: 16px; color: #5C6B66;
        }
        .fmd-icon-btn:hover { border-color: #16211D; color: #16211D; }
        .fmd-slider {
          -webkit-appearance: none; appearance: none;
          width: 100%; height: 4px; border-radius: 999px;
          background: #DEE3E0; outline: none;
        }
        .fmd-slider::-webkit-slider-thumb {
          -webkit-appearance: none; width: 16px; height: 16px;
          border-radius: 50%; background: #16211D; cursor: pointer;
        }
        .fmd-switch {
          width: 38px; height: 22px; border-radius: 999px; position: relative;
          background: #DEE3E0; cursor: pointer; transition: background 0.15s ease; border: none; flex-shrink: 0;
        }
        .fmd-switch.on { background: #0E8F5F; }
        .fmd-switch-knob {
          position: absolute; top: 2px; left: 2px; width: 18px; height: 18px;
          border-radius: 50%; background: #FFFFFF; transition: transform 0.15s ease;
        }
        .fmd-switch.on .fmd-switch-knob { transform: translateX(16px); }
        @keyframes fmd-sweep {
          0% { transform: rotate(0deg); }
          100% { transform: rotate(360deg); }
        }
        @keyframes fmd-pulse {
          0%, 100% { opacity: 1; }
          50% { opacity: 0.45; }
        }
        @keyframes fmd-flash {
          0%, 100% { opacity: 0; }
          20%, 60% { opacity: 1; }
        }
        .fmd-arc { animation: fmd-sweep 1.8s linear infinite; transform-origin: center; }
        .fmd-dot { animation: fmd-pulse 1.5s ease-in-out infinite; }
        .fmd-alert-flash { animation: fmd-flash 0.9s ease-in-out; }
        ::selection { background: #16211D; color: #F3F5F4; }
      `}</style>

      <div style={{ width: "100%", maxWidth: "1000px", padding: "56px 24px 72px" }}>
        {/* Header */}
        <div style={{ marginBottom: "40px" }}>
          <div
            style={{
              fontFamily: "'IBM Plex Mono', monospace",
              fontSize: "12px",
              letterSpacing: "0.14em",
              color: "#5C6B66",
              marginBottom: "10px",
              textTransform: "uppercase",
            }}
          >
            Screening kiosk · entrance 02
          </div>
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", flexWrap: "wrap", gap: "12px" }}>
            <h1
              style={{
                fontFamily: "'Space Grotesk', sans-serif",
                fontWeight: 700,
                fontSize: "40px",
                margin: 0,
                letterSpacing: "-0.01em",
              }}
            >
              Mask check
            </h1>
            <div style={{ display: "flex", alignItems: "center", gap: "16px" }}>
              <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
                <span
                  className="fmd-dot"
                  style={{
                    width: "9px",
                    height: "9px",
                    borderRadius: "50%",
                    background: armed ? "#0E8F5F" : "#B7C0BB",
                    display: "inline-block",
                  }}
                />
                <span style={{ fontSize: "13px", color: "#5C6B66", fontWeight: 500 }}>
                  {armed ? "Camera live" : "Camera off"}
                </span>
              </div>
              <button
                className="fmd-icon-btn"
                onClick={() => setSettingsOpen((v) => !v)}
                aria-label="Settings"
                title="Settings"
              >
                ⚙
              </button>
            </div>
          </div>
        </div>

        {/* Settings panel */}
        {settingsOpen && (
          <div
            style={{
              background: "#FFFFFF",
              border: "1px solid #DEE3E0",
              borderRadius: "20px",
              padding: "22px 26px",
              marginBottom: "28px",
              display: "grid",
              gridTemplateColumns: "1fr 1fr",
              gap: "22px",
            }}
          >
            <div>
              <div style={{ display: "flex", justifyContent: "space-between", marginBottom: "8px" }}>
                <span style={{ fontSize: "13px", fontWeight: 600 }}>Confidence threshold</span>
                <span style={{ fontSize: "13px", color: "#5C6B66" }}>
                  {Math.round(confidenceThreshold * 100)}%
                </span>
              </div>
              <input
                className="fmd-slider"
                type="range"
                min="0.5"
                max="0.95"
                step="0.05"
                value={confidenceThreshold}
                onChange={(e) => setConfidenceThreshold(parseFloat(e.target.value))}
              />
              <div style={{ fontSize: "12px", color: "#8A968F", marginTop: "6px" }}>
                Below this, results are marked as needing review.
              </div>
            </div>

            <div>
              <div style={{ display: "flex", justifyContent: "space-between", marginBottom: "8px" }}>
                <span style={{ fontSize: "13px", fontWeight: 600 }}>Auto-scan interval</span>
                <span style={{ fontSize: "13px", color: "#5C6B66" }}>{scanInterval}s</span>
              </div>
              <input
                className="fmd-slider"
                type="range"
                min="2"
                max="10"
                step="1"
                value={scanInterval}
                onChange={(e) => setScanInterval(parseInt(e.target.value, 10))}
              />
              <div style={{ fontSize: "12px", color: "#8A968F", marginTop: "6px" }}>
                How often live monitoring scans while it's on.
              </div>
            </div>

            <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between" }}>
              <div>
                <div style={{ fontSize: "13px", fontWeight: 600 }}>Alert sound</div>
                <div style={{ fontSize: "12px", color: "#8A968F" }}>Beep when someone is flagged</div>
              </div>
              <button
                className={`fmd-switch ${soundEnabled ? "on" : ""}`}
                onClick={() => setSoundEnabled((v) => !v)}
                aria-label="Toggle alert sound"
              >
                <span className="fmd-switch-knob" />
              </button>
            </div>

            <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between" }}>
              <div>
                <div style={{ fontSize: "13px", fontWeight: 600 }}>Live monitoring</div>
                <div style={{ fontSize: "12px", color: "#8A968F" }}>
                  {armed ? "Scans automatically while camera is on" : "Arm the camera first"}
                </div>
              </div>
              <button
                className={`fmd-switch ${autoScan ? "on" : ""}`}
                onClick={() => setAutoScan((v) => !v)}
                disabled={!armed}
                aria-label="Toggle live monitoring"
              >
                <span className="fmd-switch-knob" />
              </button>
            </div>
          </div>
        )}

        {/* Stats bar */}
        <div
          style={{
            display: "grid",
            gridTemplateColumns: "repeat(4, 1fr)",
            gap: "12px",
            marginBottom: "28px",
          }}
        >
          {[
            { label: "Total scans", value: totalScans },
            { label: "Cleared", value: clearedCount, color: "#0E8F5F" },
            { label: "Flagged", value: flaggedCount, color: "#C4351C" },
            {
              label: "Compliance rate",
              value: complianceRate === null ? "—" : `${complianceRate}%`,
              color: "#16211D",
            },
          ].map((stat) => (
            <div
              key={stat.label}
              style={{
                background: "#FFFFFF",
                border: "1px solid #DEE3E0",
                borderRadius: "18px",
                padding: "16px 18px",
              }}
            >
              <div
                style={{
                  fontSize: "11.5px",
                  fontWeight: 600,
                  color: "#8A968F",
                  textTransform: "uppercase",
                  letterSpacing: "0.05em",
                  marginBottom: "6px",
                }}
              >
                {stat.label}
              </div>
              <div
                style={{
                  fontFamily: "'Space Grotesk', sans-serif",
                  fontWeight: 700,
                  fontSize: "24px",
                  color: stat.color || "#16211D",
                }}
              >
                {stat.value}
              </div>
            </div>
          ))}
        </div>

        {/* Main grid */}
        <div style={{ display: "grid", gridTemplateColumns: "1.25fr 1fr", gap: "28px" }}>
          {/* Viewport */}
          <div>
            <div
              style={{
                position: "relative",
                background: "#E7EBE9",
                borderRadius: "28px",
                aspectRatio: "4 / 3",
                overflow: "hidden",
                border: "1px solid #DEE3E0",
              }}
            >
              {!armed && !stillFrame && (
                <div
                  style={{
                    position: "absolute",
                    inset: 0,
                    display: "flex",
                    flexDirection: "column",
                    alignItems: "center",
                    justifyContent: "center",
                    gap: "6px",
                    color: "#9AA6A0",
                  }}
                >
                  <div
                    style={{
                      width: "72px",
                      height: "72px",
                      borderRadius: "50%",
                      border: "2px dashed #C7D0CC",
                    }}
                  />
                  <span style={{ fontSize: "13px", marginTop: "10px", fontWeight: 500 }}>
                    No camera signal
                  </span>
                  <span style={{ fontSize: "12px", color: "#B7C0BB" }}>
                    Arm the camera to begin
                  </span>
                </div>
              )}

              <video
                ref={videoRef}
                muted
                playsInline
                style={{
                  width: "100%",
                  height: "100%",
                  objectFit: "cover",
                  display: armed && !stillFrame ? "block" : "none",
                  transform: "scaleX(-1)",
                }}
              />

              {stillFrame && (
                <img
                  src={stillFrame}
                  alt="Uploaded photo for scanning"
                  style={{ width: "100%", height: "100%", objectFit: "cover" }}
                />
              )}

              {/* Idle face guide, shown until real detections exist */}
              {(armed || stillFrame) && faces.length === 0 && (
                <svg
                  width="100%"
                  height="100%"
                  viewBox="0 0 400 300"
                  style={{ position: "absolute", inset: 0, pointerEvents: "none" }}
                >
                  <ellipse
                    cx="200"
                    cy="150"
                    rx="88"
                    ry="108"
                    fill="none"
                    stroke={meta.ring}
                    strokeWidth="2.5"
                    strokeDasharray="10 8"
                    opacity="0.9"
                  />
                  {scanning && (
                    <g className="fmd-arc" style={{ transformBox: "fill-box", transformOrigin: "200px 150px" }}>
                      <path
                        d="M 200 42 A 108 108 0 0 1 288 150"
                        fill="none"
                        stroke="#1F6FEB"
                        strokeWidth="4"
                        strokeLinecap="round"
                      />
                    </g>
                  )}
                </svg>
              )}

              {/* Multi-face detection boxes from the last scan */}
              {faces.map((f, i) => {
                const fm = STATUS_META[f.status] || STATUS_META.ERROR;
                const box = f.box || {};
                return (
                  <div
                    key={i}
                    style={{
                      position: "absolute",
                      left: `${(box.x ?? 0) * 100}%`,
                      top: `${(box.y ?? 0) * 100}%`,
                      width: `${(box.w ?? 0) * 100}%`,
                      height: `${(box.h ?? 0) * 100}%`,
                      border: `2.5px solid ${fm.color}`,
                      borderRadius: "10px",
                      pointerEvents: "none",
                    }}
                  >
                    <span
                      style={{
                        position: "absolute",
                        top: "-24px",
                        left: "0",
                        background: fm.color,
                        color: "#FFFFFF",
                        fontSize: "11px",
                        fontWeight: 600,
                        padding: "3px 8px",
                        borderRadius: "999px",
                        whiteSpace: "nowrap",
                      }}
                    >
                      {fm.label}
                      {typeof f.confidence === "number" ? ` ${Math.round(f.confidence * 100)}%` : ""}
                    </span>
                  </div>
                );
              })}

              {/* Flash overlay for flagged results */}
              {alertFlash && (
                <div
                  className="fmd-alert-flash"
                  style={{
                    position: "absolute",
                    inset: 0,
                    background: "rgba(196,53,28,0.28)",
                    pointerEvents: "none",
                  }}
                />
              )}

              <canvas ref={canvasRef} style={{ display: "none" }} />
            </div>

            {/* Controls */}
            <div style={{ display: "flex", gap: "10px", marginTop: "16px", flexWrap: "wrap" }}>
              {!armed ? (
                <button className="fmd-btn" onClick={armCamera}>
                  Arm camera
                </button>
              ) : (
                <button className="fmd-btn" onClick={disarmCamera}>
                  Turn off camera
                </button>
              )}
              <button
                className="fmd-btn fmd-btn-primary"
                onClick={runScan}
                disabled={(!armed && !stillFrame) || scanning}
              >
                {scanning ? "Scanning…" : "Run scan"}
              </button>
              <button
                className={`fmd-btn ${autoScan ? "fmd-btn-active" : ""}`}
                onClick={() => setAutoScan((v) => !v)}
                disabled={!armed}
                title={!armed ? "Arm the camera first" : ""}
              >
                {autoScan ? "Live monitoring on" : "Live monitoring off"}
              </button>
              <button className="fmd-btn" onClick={() => fileInputRef.current?.click()}>
                Upload photo
              </button>
              <input
                ref={fileInputRef}
                type="file"
                accept="image/*"
                onChange={handleFileUpload}
                style={{ display: "none" }}
              />
            </div>

            {cameraError && (
              <div style={{ marginTop: "12px", fontSize: "13px", color: "#C4351C" }}>
                {cameraError}
              </div>
            )}
          </div>

          {/* Status panel */}
          <div style={{ display: "flex", flexDirection: "column", gap: "16px" }}>
            <div
              style={{
                background: meta.bg,
                borderRadius: "24px",
                padding: "26px",
              }}
            >
              <div
                style={{
                  fontSize: "12px",
                  fontWeight: 600,
                  color: "#5C6B66",
                  marginBottom: "12px",
                  textTransform: "uppercase",
                  letterSpacing: "0.06em",
                }}
              >
                Result
              </div>
              <div
                style={{
                  display: "inline-flex",
                  alignItems: "center",
                  gap: "8px",
                  fontFamily: "'Space Grotesk', sans-serif",
                  fontWeight: 700,
                  fontSize: "28px",
                  color: meta.color,
                  marginBottom: "10px",
                }}
              >
                <span
                  style={{
                    width: "12px",
                    height: "12px",
                    borderRadius: "50%",
                    background: meta.color,
                    display: "inline-block",
                  }}
                />
                {meta.label}
              </div>
              <div style={{ fontSize: "14px", color: "#3A473F", lineHeight: 1.5 }}>
                {detail}
              </div>
            </div>

            <div
              style={{
                background: "#FFFFFF",
                border: "1px solid #DEE3E0",
                borderRadius: "24px",
                padding: "22px",
                flex: 1,
                minHeight: "240px",
              }}
            >
              <div
                style={{
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "space-between",
                  marginBottom: "14px",
                }}
              >
                <div
                  style={{
                    fontSize: "12px",
                    fontWeight: 600,
                    color: "#5C6B66",
                    textTransform: "uppercase",
                    letterSpacing: "0.06em",
                  }}
                >
                  Recent scans
                </div>
                <div style={{ display: "flex", gap: "10px" }}>
                  <button
                    onClick={exportLog}
                    disabled={log.length === 0}
                    style={{
                      background: "none",
                      border: "none",
                      padding: 0,
                      fontSize: "12px",
                      fontWeight: 600,
                      color: log.length === 0 ? "#C7D0CC" : "#1F6FEB",
                      cursor: log.length === 0 ? "not-allowed" : "pointer",
                    }}
                  >
                    Export CSV
                  </button>
                  <button
                    onClick={clearLog}
                    disabled={log.length === 0}
                    style={{
                      background: "none",
                      border: "none",
                      padding: 0,
                      fontSize: "12px",
                      fontWeight: 600,
                      color: log.length === 0 ? "#C7D0CC" : "#C4351C",
                      cursor: log.length === 0 ? "not-allowed" : "pointer",
                    }}
                  >
                    Clear
                  </button>
                </div>
              </div>
              {log.length === 0 ? (
                <div style={{ fontSize: "13px", color: "#B7C0BB" }}>
                  Nothing scanned yet this session.
                </div>
              ) : (
                <div style={{ display: "flex", flexDirection: "column", gap: "12px" }}>
                  {visibleLog.map((entry) => {
                    const m = STATUS_META[entry.status];
                    return (
                      <div
                        key={entry.id}
                        style={{
                          display: "flex",
                          gap: "10px",
                          alignItems: "flex-start",
                          paddingBottom: "12px",
                          borderBottom: "1px solid #EEF1EF",
                          fontSize: "13px",
                        }}
                      >
                        <span
                          style={{
                            width: "8px",
                            height: "8px",
                            borderRadius: "50%",
                            background: m.color,
                            marginTop: "5px",
                            flexShrink: 0,
                          }}
                        />
                        <div style={{ flex: 1 }}>
                          <div style={{ display: "flex", justifyContent: "space-between" }}>
                            <span style={{ fontWeight: 600, color: m.color }}>{m.label}</span>
                            <span style={{ color: "#B7C0BB", fontFamily: "'IBM Plex Mono', monospace", fontSize: "11px" }}>
                              {entry.time}
                            </span>
                          </div>
                          <div style={{ color: "#5C6B66", marginTop: "2px" }}>{entry.detail}</div>
                        </div>
                      </div>
                    );
                  })}
                  {log.length > 8 && (
                    <div style={{ fontSize: "12px", color: "#B7C0BB" }}>
                      +{log.length - 8} earlier scans included in export
                    </div>
                  )}
                </div>
              )}
            </div>
          </div>
        </div>

        <div
          style={{
            marginTop: "36px",
            paddingTop: "18px",
            borderTop: "1px solid #DEE3E0",
            fontSize: "12.5px",
            color: "#8A968F",
            lineHeight: 1.6,
          }}
        >
          Connects to a Flask endpoint at {API_URL}. Start the backend (app.py) before
          scanning — update API_URL at the top of this file if it's hosted elsewhere.
        </div>
      </div>
    </div>
  );
}
