# DermAI: Skin Disease Detector from Mobile Images Using Deep Learning

A full-stack platform for screening skin lesions from phone or dermoscopic photos. It has a FastAPI backend, a web frontend, PyTorch models trained on HAM10000, Grad-CAM explanations, case management, reports, dashboards, evaluation, model versioning and a Docker deployment.

> **Screening and decision support only.** DermAI does not make a medical diagnosis. Every output says so, and a qualified clinician must interpret the result.

---

## 1. Quick start (5 minutes, no GPU needed)

**Windows 11 / Python 3.11 (recommended package route):** run `setup_windows.cmd`, then `verify_windows.cmd`, then `run_local.cmd` from CMD. See `WINDOWS_SETUP_NOTES.md`. This route uses SQLite and avoids the optional SQLAlchemy compiled C extension.

**Windows:** double-click `run.bat`
**Linux / macOS:** `./run.sh`

Or do it by hand:

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows   (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
copy .env.example .env            # Linux/macOS: cp .env.example .env
uvicorn app.main:app --reload
```

Open **http://localhost:8000**. API docs are at **http://localhost:8000/api/docs**.

Sign in as the administrator created on first start:
`admin@dermai.local` / `Admin@12345`. **Change it** in `.env` (`ADMIN_EMAIL`, `ADMIN_PASSWORD`) before the first run, or later from the account menu.

The app works immediately with the built-in rule engine **v0.1**. For real deep-learning predictions, train a model (section 3).

### With Docker (PostgreSQL)
```bash
cp .env.example .env
docker compose up --build
```
The database data, uploads (`storage/`) and models (`models/`) are kept across restarts.

---

## 2. Architecture

```
Phone / browser ──► Web UI (app/static/index.html, served by FastAPI)
                      │  capture/upload → crop/rotate on device
                      ▼
              FastAPI  /api/*   (JWT + OAuth2 password flow, role-based access, audit log)
   ┌──────────────────┼───────────────────────────────────────────────┐
   │ Quality check    │ Preprocessing      │ Segmentation             │
   │ blur, exposure,  │ gray-world colour, │ Otsu + morphology        │
   │ contrast, res.,  │ hair removal       │ (or U-Net if trained)    │
   │ lesion visibility│ (black-hat+inpaint)│ → mask → ROI             │
   ├──────────────────┴────────────────────┴──────────────────────────┤
   │ Classifier: ResNet / DenseNet / EfficientNet / MobileNet /       │
   │ ConvNeXt / ViT / Swin / Ensemble (PyTorch, transfer learning)    │
   │ → top-N probabilities → dataset-based risk group                 │
   │ Explainability: Grad-CAM / Grad-CAM++ (CNNs), occlusion (ViT)    │
   └──────────────────────────────────────────────────────────────────┘
          │                         │                        │
   SQLite / PostgreSQL       storage/cases/<id>/*.jpg   models/registry.json
   users, cases, notes,      original, preprocessed,    versions, metrics,
   notifications, audit      mask, attention, ROI       active model
```

| Folder | Contents |
|---|---|
| `app/main.py` | FastAPI app, startup (creates tables and the admin account), health check |
| `app/routers/` | `auth`, `cases`, `reports`, `insights` (dashboard, notifications, evaluation, models), `admin` |
| `app/ml/` | `quality`, `preprocess`, `segmentation`, `features`, `classifier`, `explain`, `metrics`, `registry`, `archs`, `unet`, `pipeline` |
| `app/static/index.html` | Frontend (no build step) |
| `ml/` | Dataset download, EDA, training, evaluation, ensemble, U-Net training |
| `notebooks/` | Google Colab training notebook |
| `tests/` | pytest: pipeline, metrics, reports, end-to-end API |

---

## 3. Dataset and training

**Dataset:** HAM10000 (Tschandl, Rosendahl & Kittler, *Scientific Data* 2018). It has 10,015 dermatoscopic images in 7 classes: MEL, NV, BCC, AKIEC, BKL, DF, VASC. The licence is CC BY-NC 4.0 (non-commercial, so it is fine for academic projects).

```bash
# 1) download (needs ~/.kaggle/kaggle.json) - or put the zip in data/raw/ and add --skip-download
python -m ml.download_ham10000

# 2) exploratory analysis -> data/ham10000/eda/
python -m ml.eda

# 3) train (GPU strongly recommended: use notebooks/DermAI_train_colab.ipynb on a free Colab T4)
python -m ml.train --arch efficientnet_b0 --version v1.1 --epochs 20
python -m ml.train --arch resnet50        --version v1.0
python -m ml.train --arch densenet121     --version v2.0
python -m ml.train --arch vit_b_16        --version v2.1 --lr 1e-4 --batch 24
python -m ml.make_ensemble --members v1.1 v2.0 v2.1 --version v3.0

# 4) compare
python -m ml.evaluate --compare           # -> models/comparison.csv
```

Training choices:
- **Lesion-level split.** HAM10000 has several images of the same lesion. Splits are grouped by `lesion_id` (70/15/15, stratified, seed 42), so the same lesion never appears in both train and test. Without this the test score is inflated.
- **Shared preprocessing.** Training uses the same `standardize()` (colour constancy, hair removal, CLAHE) as the API. It runs once and is cached in `data/ham10000/std_<size>/`.
- **Class imbalance.** NV is about 67% of the images. Training uses focal loss with class weights by default; you can use `--loss weighted`, `--loss ce` or `--sampler` instead.
- **Training setup:** augmentation (random crop, flips, rotation, colour jitter, random erasing), a frozen-backbone warm-up, AdamW with warm-up then cosine LR, mixed precision, early stopping on validation balanced accuracy, and horizontal-flip test-time augmentation.
- **Outputs:** each run writes `models/<version>/model.pt`, `metrics.json` (all metrics), `predictions.csv`, `history.json` and `confusion_matrix.png`, then adds the model to `models/registry.json`.
- **Metrics:** accuracy, balanced accuracy, macro precision, recall (sensitivity), specificity and F1, MCC, one-vs-rest AUC-ROC, per-class TP/FP/FN/TN and the confusion matrix.

After training on Colab, download `models.zip` and unzip it into `models/`. In the app, go to **Models → Rescan registry → Deploy**. The deployed model is used for every new analysis, and older versions stay available for rollback.

**Optional U-Net segmentation:** run `python -m ml.train_segmentation --images ... --masks ...` on ISIC 2018 Task 1. This saves `models/unet/unet.pt`, which the API then uses automatically, and reports Dice, IoU, pixel accuracy, sensitivity and specificity.

`--mlflow` logs runs to MLflow (`pip install mlflow`, then `mlflow ui`).

---

## 4. Roles

| Role | Can do |
|---|---|
| Patient / general user | Analyse their own images, see their own history, reports and dashboard |
| Dermatologist / clinician | See all cases, add clinical notes, confirm the diagnosis (ground truth), compare cases, see the review queue |
| Medical researcher | See de-identified cases (no patient reference, history or notes), dashboards, evaluation |
| Data scientist / ML engineer | Evaluation, model registry, deploy and roll back, choose the model per analysis |
| Administrator | Everything, plus user management, role changes and the audit log |

Self-registration creates a Patient account. The admin assigns other roles under **Admin**. A role change or **Sign out everywhere** revokes existing tokens.

---

## 5. API overview (full interactive docs at `/api/docs`)

| Method | Path | Purpose |
|---|---|---|
| POST | `/api/auth/register`, `/api/auth/login`, `/api/auth/token` | Create account, sign in, get a JWT (OAuth2 password flow) |
| GET/PUT | `/api/auth/me`, POST `/api/auth/password`, `/api/auth/logout` | Profile, change password, sign out |
| POST | `/api/cases` (multipart) | Upload an image with case details; runs the quality check |
| POST | `/api/cases/{id}/analyze` | Run the AI analysis (`override_quality` for Poor images) |
| GET | `/api/cases`, `/api/cases/{id}`, `/api/cases/{id}/image/{orig,pre,mask,cam,roi}` | History (filter by search, risk or date) and images |
| GET | `/api/cases/{a}/compare/{b}` | Follow-up comparison |
| POST/PUT | `/api/cases/{id}/notes`, `/api/cases/{id}/confirm` | Clinical notes, confirmed diagnosis |
| GET | `/api/reports/{id}/pdf\|json\|csv`, `/api/reports/cases.csv\|json` | Reports and exports |
| GET | `/api/dashboard`, `/api/notifications` | Role-aware dashboard, alerts |
| POST/GET | `/api/evaluate`, `/api/evaluate/confirmed` | Metrics from a CSV file, or from clinician-confirmed cases |
| GET/POST | `/api/models`, `/api/models/{v}/activate`, `/api/models/reload` | Model registry, deploy, rollback |
| GET/POST/PUT | `/api/admin/users`, `/api/admin/audit` | User management, audit log |
| GET | `/api/health` | Database, PyTorch, device and active-model status |

---

## 6. Risk categories and alerts

The risk level comes only from **dataset labels** (HAM10000 diagnostic groups). No clinical thresholds are invented:
- MEL and BCC (malignant) → **High risk**. AKIEC (pre-malignant / in situ) → **Moderate**. NV, BKL, DF and VASC (benign) → **Low**.
- **Requires clinical review** when confidence is below 50%, the top two classes are within 10 points, image quality is Poor, or no lesion was found. These are thresholds set by this project's research protocol (`app/ml/classes.py`).

Notification levels are Informational, Low, Medium and High. Messages say "the AI suggests … clinical review recommended" and never "diagnosed".

---

## 7. Testing

```bash
pytest -q
```
The tests cover image validation, quality grading, preprocessing, segmentation, the full analysis pipeline, metrics, risk rules, PDF/CSV/JSON reports and an end-to-end API flow (register → upload → analyse → report → role change → confirm → evaluate). GitHub Actions (`.github/workflows/ci.yml`) runs the tests and builds the Docker image on every push.

---

## 8. Deploying to the cloud

**AWS EC2 (simplest):** start an Ubuntu t3.medium instance and install Docker. Copy the project, including `models/`, and set a strong `SECRET_KEY` and `ADMIN_PASSWORD` in `.env`. Run `docker compose up -d --build`. Open port 8000, or put Nginx or Caddy in front for HTTPS.
**Managed alternatives:** AWS RDS PostgreSQL or Azure Database for PostgreSQL (set `DATABASE_URL`). Run the container on AWS App Runner or ECS, or on Azure Container Apps. Mount persistent storage for `storage/` and `models/`.

Production checklist: HTTPS only, a strong `SECRET_KEY`, `CORS_ORIGINS` set to your domain, `ALLOW_REGISTRATION=false` if accounts should be invite-only, regular database backups, and de-identified images only.

---

## 9. Limitations (state these in your report)

- HAM10000 contains **dermoscopic** images. Accuracy on ordinary phone photos will be lower. For real mobile use, fine-tune on a mobile-image dataset such as PAD-UFES-20.
- The dataset is skewed towards lighter skin types. Performance on darker skin is not established.
- The rule engine v0.1 is a working fallback for demos, not a validated model.
- Grad-CAM shows which regions influenced the model, not whether the prediction is correct.
