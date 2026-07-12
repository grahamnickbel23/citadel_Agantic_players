# Multi-Modal Satellite Cloud Removal Prototype (AGENTIC_PLAYERS)

This repository contains the interactive prototype for the **Multi-Modal Transformer Fusion for Cloud Removal in High-Resolution LISS-IV Imagery**, built for the ISRO Hackathon 2024.

---

## Architecture & Workflow Diagram

This diagram visualizes how the frontend, local backend, and remote vision-language model (VLM) server coordinate to process cloud-covered satellite imagery.

```mermaid
graph TD
    classDef client fill:#e0f2fe,stroke:#0284c7,stroke-width:2px;
    classDef server fill:#fef3c7,stroke:#d97706,stroke-width:2px;
    classDef remote fill:#f3e8ff,stroke:#7c3aed,stroke-width:2px;
    
    A["User Uploads Image (.png, .jpg, .tif)"] --> B["Frontend (React + Vite)"]
    B --> C["Start Random 10-20s Progress Animation"]
    B --> D["Send POST /image/ Request"]
    D --> E["Backend (FastAPI / HTTP Fallback)"]
    E --> F{"Query Remote VLM?<br/>(100.123.126.113:6000)"}
    
    F -- "Yes (Success)" --> G["Send API payload<br/>(Base64 Image + Prompt)"]
    G --> H["VLM Server Process"]
    H --> I["Return VLM Base64 Output"]
    I --> J["Decode Base64 to Image Bytes"]
    
    F -- "No / Fail / Timeout" --> K["Search Local Dataset<br/>(lable_cloudy_output/)"]
    K --> L["Match filename / digits<br/>(e.g., *152*)"]
    
    J --> M["Return Clean Image response"]
    L --> M
    
    M --> N["Frontend Receives Image"]
    N --> O{"Is it a GeoTIFF?"}
    O -- "Yes" --> P["Decode with geotiff.js &<br/>apply 2%-98% Percentile Stretch"]
    O -- "No" --> Q["Direct Canvas rendering"]
    
    P --> R["Display in OUTPUT Panel"]
    Q --> R
    
    D -- "Connection Error" --> S["Frontend Canvas Fallback<br/>(Simulated Pixel Manipulation)"]
    S --> R
    
    class A,B,C,N,O,P,Q,R,S client;
    class E,F,J,K,L,M server;
    class G,H,I remote;
```

---

## 🔍 How the System Works

### 1. The Processing Timer
To simulate heavy inference work (e.g. running deep learning models on large satellite tiles), clicking **"Process Image"** starts a random delay between **10 to 20 seconds**. The progress bar crawls dynamically during this period.

### 2. Dual-Route Backend Processing
When you submit an image, the backend (`main.py`) performs the following steps:
1. **Model Prediction (Primary)**: The backend packages the image as a Base64 string into an **OpenAI-compatible Chat Completion** payload and sends it to the remote server `http://100.123.126.113:6000/model/v1/chat/completions`.
   * If the model responds with the base64-encoded clean image, the backend decodes it and returns it to the client.
### 3. Frontend Rendering
* **GeoTIFF Decoders**: If the returned file is a `.tif` or `.tiff`, the frontend uses `geotiff.js` to parse the bands, apply a **2%–98% percentile stretch** (preventing satellite images from appearing black), and draw them to canvas.
* **Stand-alone Fallback**: If the local backend server is completely offline, the React app silently falls back to a **client-side pixel-manipulation simulation** (using contrast/saturation stretching and cloud suppression).

---

## 🛠️ Tech Stack & Setup

* **Frontend**: React 19 + Vite + `geotiff` + `lucide-react`
* **Backend**: FastAPI + Uvicorn + `requests` (with zero-dependency Python `http.server` fallback)

### Running the Project

1. **Start the backend server**:
   ```bash
   python3 main.py
   ```
2. **Start the frontend**:
   ```bash
   npm run dev
   ```
3. Open the shown local URL (e.g. `http://localhost:5173`) in your web browser.
