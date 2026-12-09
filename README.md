# EuroSAT Land Cover Classifier API

![EuroSAT classifier web interface](docs/screenshot.png)

A FastAPI service that classifies 64x64 satellite image patches into 10 land-cover classes using a fine-tuned ResNet18. Packaged with Docker, tested with pytest, checked by GitHub Actions CI, and deployed on Render.

**Live demo:** https://eurosat-api-cxs0.onrender.com

> The service runs on Render's free plan and sleeps after 15 minutes without requests. The first request after a pause can take about 50 seconds.

## Model

This API serves the model trained in the companion repository: [eurosat-transfer-learning](https://github.com/haticeikrakalkan/eurosat-transfer-learning).

- Base model: ResNet18 pretrained on ImageNet
- Dataset: EuroSAT (`nielsr/eurosat-demo` on Hugging Face), 27,000 images, 64x64 pixels, 10 classes
- Feature extraction: 92.1% validation accuracy
- Fine-tuning (layer4 + fc, Adam, lr=1e-4, 3 epochs): 97.5% validation accuracy
- Final model (v2) on the test set: **96.5% accuracy**, loss 0.0909

The model was trained only on 64x64 Sentinel-2 patches, so ordinary photos may give unreliable results.

## API

| Method | Endpoint   | Description                                                     |
|--------|------------|-----------------------------------------------------------------|
| GET    | `/`        | Web interface (upload an image, see the top 3 predictions)      |
| GET    | `/health`  | Health check, returns `{"status": "ok"}`                        |
| POST   | `/predict` | Upload an image (form field `file`), returns the prediction     |

Example response of `POST /predict`:

```json
{
  "class": "Highway",
  "confidence": 0.9999,
  "top3": [
    {"class": "Highway", "confidence": 0.9999},
    {"class": "HerbaceousVegetation", "confidence": 0.00004},
    {"class": "Industrial", "confidence": 0.000004}
  ]
}
```

If the uploaded file is not a valid image, the API returns `400` with the message `The uploaded file is not a valid image.`

Example request:

```
curl -X POST -F "file=@tests/image.jpg" https://eurosat-api-cxs0.onrender.com/predict
```

## Project structure

```
eurosat-api/
├── main.py              # FastAPI app and endpoints
├── model.py             # load_model(): builds ResNet18 and loads the weights
├── predict.py           # preprocessing and prediction logic
├── static/index.html    # web interface
├── tests/
│   ├── test_api.py          # API tests
│   ├── make_dummy_model.py  # creates a random-weight model for CI
│   └── image.jpg            # test image
├── Dockerfile
├── pytest.ini
├── requirements.txt
└── .github/workflows/ci.yml
```

## Run locally

1. Create a virtual environment and install the dependencies:

   ```
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. Download the model weights `resnet18_eurosat_v2.pth` from the [Releases page](https://github.com/haticeikrakalkan/eurosat-api/releases) and put the file in a `models/` folder.

3. Start the server:

   ```
   python -m uvicorn main:app --reload
   ```

4. Open http://127.0.0.1:8000

The model path can be changed with the `MODEL_PATH` environment variable (default: `models/resnet18_eurosat_v2.pth`).

## Run with Docker

```
docker build -t eurosat-api .
docker run -p 8000:8000 eurosat-api
```

Then open http://127.0.0.1:8000.

How the image is built:

- CPU-only PyTorch is installed from the official PyTorch CPU index, which keeps the image much smaller than the default CUDA build.
- Dependencies are installed before the source code is copied, so code changes do not trigger a new torch download (Docker layer cache).
- The model weights are not stored in Git. During the build they are downloaded from the GitHub Release.
- The server listens on the `PORT` environment variable (default 8000), as required by Render.

## Tests

```
pytest -v
```

The tests use FastAPI's `TestClient` and cover:

- `/health` returns 200 and `{"status": "ok"}`
- `/predict` with a valid image returns 200, the keys `class`, `confidence`, `top3`, three predictions, and a confidence between 0 and 1
- `/predict` with an invalid file returns 400 and the expected message

The tests check the API contract, not the model accuracy.

## CI/CD

- **CI:** GitHub Actions runs the tests on every push and pull request to `main`. The real model is not in the repository, so CI generates a random-weight ResNet18 with `tests/make_dummy_model.py` and points `MODEL_PATH` to it.
- **Workflow:** every change goes through a feature branch and a pull request. `main` only receives changes after CI is green.
- **Deploy:** Render builds the Dockerfile and redeploys automatically after a merge to `main`.

## Tech stack

Python, PyTorch, torchvision, FastAPI, Uvicorn, Pillow, pytest, Docker, GitHub Actions, Render.