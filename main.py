import os
import re
import shutil
from pathlib import Path
import base64
import requests
import json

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
    @app.post("/image/")
    @app.post("/image")
    async def search_image(file: UploadFile = File(...)):
        # Save file to uploads folder
        upload_path = UPLOAD_FOLDER / file.filename
        file_content = await file.read()
        with open(upload_path, "wb") as buffer:
            buffer.write(file_content)

        # Reset file seek position in case needed later
        await file.seek(0)

        # Try to query the model server at http://100.123.126.113:6000/model/v1 in OpenAI API format
        try:
            ext = upload_path.suffix.lower()
            if ext in ('.png',):
                mime_type = 'image/png'
            elif ext in ('.jpg', '.jpeg'):
                mime_type = 'image/jpeg'
            elif ext in ('.tif', '.tiff'):
                mime_type = 'image/tiff'
            else:
                mime_type = 'image/png'

            base64_image = base64.b64encode(file_content).decode('utf-8')
            
            payload = {
                "model": "cloud-removal-model",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": "Please remove the clouds from this satellite image and return only the base64 encoded clear image content."
                            },
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:{mime_type};base64,{base64_image}"
                                }
                            }
                        ]
                    }
                ]
            }

            headers = {
                "Content-Type": "application/json"
            }

            model_url = "http://100.123.126.113:6000/model/v1/chat/completions"
            print(f"Sending request to model server: {model_url}...")
            response = requests.post(model_url, json=payload, headers=headers, timeout=10)

            if response.status_code == 200:
                resp_json = response.json()
                content = resp_json["choices"][0]["message"]["content"]
                
                # Clean up markdown format if model returned it (e.g. ```base64 ... ```)
                clean_content = content.strip()
                clean_content = re.sub(r"^```[a-zA-Z0-9]*\s*", "", clean_content)
                clean_content = re.sub(r"\s*```$", "", clean_content)
                if "base64," in clean_content:
                    clean_content = clean_content.split("base64,")[1]
                
                clean_content = "".join(clean_content.split())
                
                img_bytes = base64.b64decode(clean_content)
                output_path = UPLOAD_FOLDER / f"clear_{file.filename}"
                output_path.write_bytes(img_bytes)
                print(f"Successfully processed image via model server. Saved to {output_path}")
                return FileResponse(output_path, media_type=mime_type)
            else:
                print(f"Model server returned status code {response.status_code}. Falling back to dataset search.")
        except Exception as e:
            print(f"Error calling model server: {e}. Falling back to dataset search.")

        # Fallback to local dataset matching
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
            if self.path == '/image/':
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
                file_data = body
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

                # Try to query the model server at http://100.123.126.113:6000/model/v1 in OpenAI API format
                try:
                    ext = upload_path.suffix.lower()
                    if ext in ('.png',):
                        mime_type = 'image/png'
                    elif ext in ('.jpg', '.jpeg'):
                        mime_type = 'image/jpeg'
                    elif ext in ('.tif', '.tiff'):
                        mime_type = 'image/tiff'
                    else:
                        mime_type = 'image/png'

                    base64_image = base64.b64encode(file_data).decode('utf-8')
                    payload = {
                        "model": "cloud-removal-model",
                        "messages": [
                            {
                                "role": "user",
                                "content": [
                                    {
                                        "type": "text",
                                        "text": "Please remove the clouds from this satellite image and return only the base64 encoded clear image content."
                                    },
                                    {
                                        "type": "image_url",
                                        "image_url": {
                                            "url": f"data:{mime_type};base64,{base64_image}"
                                        }
                                    }
                                ]
                            }
                        ]
                    }
                    headers = {
                        "Content-Type": "application/json"
                    }
                    
                    model_url = "http://100.123.126.113:6000/model/v1/chat/completions"
                    print(f"Fallback server sending request to model server: {model_url}...")
                    response = requests.post(model_url, json=payload, headers=headers, timeout=10)
                    
                    if response.status_code == 200:
                        resp_json = response.json()
                        content = resp_json["choices"][0]["message"]["content"]
                        
                        clean_content = content.strip()
                        clean_content = re.sub(r"^```[a-zA-Z0-9]*\s*", "", clean_content)
                        clean_content = re.sub(r"\s*```$", "", clean_content)
                        if "base64," in clean_content:
                            clean_content = clean_content.split("base64,")[1]
                        
                        clean_content = "".join(clean_content.split())
                        
                        img_bytes = base64.b64decode(clean_content)
                        
                        self.send_response(200)
                        self.send_header('Content-Type', mime_type)
                        self.send_header('Content-Length', len(img_bytes))
                        self.end_headers()
                        self.wfile.write(img_bytes)
                        print("Fallback server successfully processed image via model server.")
                        return
                    else:
                        print(f"Fallback model server returned status code {response.status_code}")
                except Exception as e:
                    print(f"Fallback server failed to query model: {e}")

                # Fallback to local dataset matching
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
        print("Serving /image endpoint on http://localhost:8000")
        socketserver.TCPServer.allow_reuse_address = True
        with socketserver.TCPServer(("", 8000), SearchImageHandler) as httpd:
            httpd.serve_forever()

if __name__ == '__main__':
    run_server()
