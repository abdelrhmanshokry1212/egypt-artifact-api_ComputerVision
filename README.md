# 🏺 Egypt Artifact Recognition API

A **FastAPI** REST service that:
1. Accepts a photo of an Egyptian artifact or monument
2. Runs **CLAHE + Test-Time Augmentation** inference on an EfficientNetV2-M model
3. Returns the detected character name, confidence score, and a **Gemini-AI generated historical brief**

Designed to power the **NileQuest** Flutter mobile app.

---

## 📁 Folder Structure

```
egypt-artifact-api/
├── api.py              ← FastAPI app (main entry point)
├── model.py            ← EfficientNetV2-M model definition
├── class_names.json    ← 22 Egyptian artifact class labels
├── checkpoints/
│   └── best_model.pth  ← ⚠️ Copy this manually (not in git)
├── requirements.txt
├── .env.example
└── .gitignore
```

---

## ⚙️ Setup

### 1. Copy the model checkpoint

```bash
# Copy best_model.pth from your training folder
cp "path/to/computer vision model/checkpoints/best_model.pth" checkpoints/
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. (Optional) Set your Gemini API key via .env

```bash
cp .env.example .env
# Edit .env and set GEMINI_API_KEY=your_key
```

---

## 🚀 Run Locally

```bash
uvicorn api:app --reload --host 0.0.0.0 --port 8000
```

API docs available at: [http://localhost:8000/docs](http://localhost:8000/docs)

---

## 📡 API Reference

### `GET /health`
```json
{ "status": "ok", "device": "cpu" }
```

### `POST /predict`
**Request:** `multipart/form-data` with field `file` (image)

**Response:**
```json
{
  "recognized": true,
  "character": "Mask of Tutankhamun",
  "confidence": 0.9234,
  "top3": [
    { "name": "Mask of Tutankhamun", "confidence": 0.9234 },
    { "name": "Nefertiti",           "confidence": 0.0412 },
    { "name": "Akhenaten",           "confidence": 0.0201 }
  ],
  "brief": "The golden death mask of Tutankhamun is one of the most iconic artifacts of ancient Egypt..."
}
```

---

## 🌐 Deploy to Railway / Render

1. Push this folder to a GitHub repository
2. Create a new project on [Railway](https://railway.app) or [Render](https://render.com)
3. Connect your GitHub repo
4. Set the **Start Command**:
   ```
   uvicorn api:app --host 0.0.0.0 --port $PORT
   ```
5. Add environment variable `GEMINI_API_KEY` in the dashboard
6. Upload `best_model.pth` to a persistent disk or object storage (Railway volumes / Render disks)
7. Copy the deployed URL and link it in your Flutter app

---

## 📱 Flutter Integration Example

```dart
import 'package:http/http.dart' as http;
import 'dart:io';

Future<Map<String, dynamic>> identifyArtifact(File imageFile) async {
  final url = Uri.parse('https://your-deployed-url.railway.app/predict');
  final request = http.MultipartRequest('POST', url);
  request.files.add(await http.MultipartFile.fromPath('file', imageFile.path));
  final response = await request.send();
  final body = await response.stream.bytesToString();
  return jsonDecode(body);
}
```

---

## 🏛️ Recognized Artifacts (22 Classes)

| # | Artifact |
|---|----------|
| 0 | Akhenaten |
| 1 | Amenhotep III and Tiye |
| 2 | Bent Pyramid of Snefru |
| 3 | Bust of Ramesses II |
| 4 | Colossal Statue of Ramesses II |
| 5 | Colossoi of Memnon |
| 6 | Goddess Isis with her child |
| 7 | Hatshepsut |
| 8 | Head Statue of Amenhotep III |
| 9 | Khafre Pyramid |
| 10 | King Thutmose III |
| 11 | Mask of Tutankhamun |
| 12 | Menkaure Pyramid |
| 13 | Nefertiti |
| 14 | Pyramid of Djoser |
| 15 | Ramesseum |
| 16 | Sphinx |
| 17 | Statue of King Zoser |
| 18 | Statue of Tutankhamun with Ankhesenamun |
| 19 | Temple of Isis in Philae |
| 20 | Temple of Kom Ombo |
| 21 | The Great Temple of Ramesses II |

---

*Built with PyTorch · EfficientNetV2-M · TTA · Gemini AI*
