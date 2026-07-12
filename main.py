import os
import re
import shutil
from pathlib import Path

# Configure paths
UPLOAD_FOLDER = Path("uploads")
DATASET_FOLDER = Path("/home/koustav-rudra/Downloads/lable_cloudy_output")

UPLOAD_FOLDER.mkdir(exist_ok=True)
DATASET_FOLDER.mkdir(exist_ok=True)

# Helper function to find a matching file
def find_matching_file(filename: str) -> Path:
    stem = Path(filename).stem
    # Strategy 1: Wildcard search matching the stem
    matches = list(DATASET_FOLDER.glob(f"*{stem}*"))
    
    # Strategy 2: Extract last/longest digit group (e.g. "152") and search f"*{digits}*"
    if not matches:
        digits = re.findall(r"\d+", stem)
        if digits:
            target_number = max(digits, key=len)
            matches = list(DATASET_FOLDER.glob(f"*{target_number}*"))
            
    if not matches:
        return None
    return matches[0]

try:
    # --- Try to run the FastAPI + Uvicorn server if installed ---
    from fastapi import FastAPI, UploadFile, File, HTTPException
    from fastapi.responses import FileResponse
    from fastapi.middleware.cors import CORSMiddleware
    import uvicorn

    app = FastAPI(title="Multi-Modal Cloud Removal Backend")

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.post("/search-image/")
    async def search_image(file: UploadFile = File(...)):
        # Save file to uploads folder
        upload_path = UPLOAD_FOLDER / file.filename
        with open(upload_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        matched_file = find_matching_file(file.filename)
        if not matched_file:
            raise HTTPException(
                status_code=404,
                detail=f"No matching image found in the dataset for filename: {file.filename}"
            )
        return FileResponse(matched_file)

    def run_server():
        print("Starting FastAPI server on http://localhost:8000")
        uvicorn.run(app, host="0.0.0.0", port=8000)

except ImportError:
    # --- Fallback: Standard Zero-Dependency HTTP Server ---
    import http.server
    import socketserver

    class SearchImageHandler(http.server.BaseHTTPRequestHandler):
        def end_headers(self):
            self.send_header('Access-Control-Allow-Origin', '*')
            self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
            self.send_header('Access-Control-Allow-Headers', 'Content-Type, Authorization')
            super().end_headers()

        def do_OPTIONS(self):
            self.send_response(200)
            self.end_headers()

        def do_POST(self):
            if self.path == '/search-image/':
                content_type = self.headers.get('Content-Type', '')
                if 'multipart/form-data' not in content_type:
                    self.send_response(400)
                    self.end_headers()
                    self.wfile.write(b"Content-Type must be multipart/form-data")
                    return

                content_length = int(self.headers.get('Content-Length', 0))
                body = self.rfile.read(content_length)

                # Extract filename from multipart payload
                filename_match = re.search(b'filename="([^"]+)"', body)
                if not filename_match:
                    self.send_response(400)
                    self.end_headers()
                    self.wfile.write(b"No filename detected in form data")
                    return

                filename = filename_match.group(1).decode('utf-8')
                
                # Save the uploaded file
                upload_path = UPLOAD_FOLDER / filename
                # Extract file contents (between first double newline and boundary)
                try:
                    parts = body.split(b'\r\n\r\n', 1)
                    if len(parts) > 1:
                        file_data = parts[1]
                        # Remove trailing boundary marker
                        boundary = content_type.split('boundary=')[-1].encode()
                        file_data = file_data.split(b'--' + boundary)[0].rstrip(b'\r\n')
                        upload_path.write_bytes(file_data)
                except Exception:
                    upload_path.write_bytes(body) # Fallback to writing full body if parsing fails

                matched_file = find_matching_file(filename)
                if not matched_file:
                    self.send_response(404)
                    self.end_headers()
                    self.wfile.write(f"No match found for filename: {filename}".encode())
                    return

                # Read and serve the matching file content
                try:
                    content = matched_file.read_bytes()
                    self.send_response(200)
                    
                    ext = matched_file.suffix.lower()
                    if ext in ('.png', '.png'):
                        self.send_header('Content-Type', 'image/png')
                    elif ext in ('.tif', '.tiff'):
                        self.send_header('Content-Type', 'image/tiff')
                    elif ext in ('.jpg', '.jpeg'):
                        self.send_header('Content-Type', 'image/jpeg')
                    else:
                        self.send_header('Content-Type', 'application/octet-stream')
                    
                    self.send_header('Content-Length', len(content))
                    self.end_headers()
                    self.wfile.write(content)
                except Exception as e:
                    self.send_response(500)
                    self.end_headers()
                    self.wfile.write(str(e).encode())
            else:
                self.send_response(404)
                self.end_headers()

        def log_message(self, format, *args):
            # Suppress default request logger to keep output clean
            print(f"[{self.log_date_time_string()}] " + (format % args))

    def run_server():
        print("FastAPI or Uvicorn not installed. Starting zero-dependency Python fallback server...")
        print("Serving search-image endpoint on http://localhost:8000")
        socketserver.TCPServer.allow_reuse_address = True
        with socketserver.TCPServer(("", 8000), SearchImageHandler) as httpd:
            httpd.serve_forever()

if __name__ == '__main__':
    run_server()
