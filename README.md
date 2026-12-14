# AI Object Remover

A small, free, ad-supported website that removes unwanted objects from photos using the open-source **LaMa image inpainting model**.

Backend: **Python 3.11+, FastAPI, Jinja2, OpenCV, Pillow, NumPy**. Frontend: **Jinja2 templates + Tailwind CSS via CDN (browser build) + Vanilla JavaScript (Canvas API, Pointer Events, Fetch)**. There is **no frontend build step**: no npm, no Node.js, no Vite/PostCSS/Tailwind CLI — just run Python. No database, no user accounts, no registration. Images are processed temporarily and deleted automatically after 15 minutes.

## Project structure

```
ai-object-remover/
|-- app/
|   |-- main.py                 # FastAPI app, lifespan, session middleware, Jinja2 pages
|   |-- config.py               # Settings from environment (.env)
|   |-- routes/
|   |   `-- image_routes.py     # POST/GET /api/jobs, /api/health
|   |-- services/
|   |   |-- inpainting_service.py  # LaMa model loaded once at startup (+ OpenCV Telea fallback)
|   |   |-- job_queue.py           # bounded queue, single worker, thread-safe jobs
|   |   |-- session_service.py     # signed cookie sessions, 1 active job/session (atomic claim)
|   |   `-- image_validation.py    # type/size/dimension/pixel validation
|   |-- templates/
|   |   |-- base.html           # SHARED base: loads Tailwind via https://cdn.tailwindcss.com
|   |   |-- index.html          # landing page (extends base.html, Tailwind utilities)
|   |   |-- editor.html         # canvas image editor (extends base.html, Tailwind utilities)
|   |   `-- simple.html         # privacy/terms page (extends base.html)
|   `-- static/
|       |-- js/editor.js        # canvas painting + Fetch polling (vanilla JS)
|       |-- js/main.js          # landing mobile nav toggle
|       `-- images/             # demo-before.png / demo-after.png
|-- storage/
|   |-- uploads/                # temporary originals (deleted after 15 min)
|   |-- masks/                  # temporary masks (deleted after 15 min)
|   `-- results/                # temporary results (deleted after 15 min)
|-- tests/
|   |-- test_api.py             # pages + CDN asserts, health, validation, 409 duplicate, 429 queue-full
|   |-- test_queue.py           # atomic session claim, cross-session isolation, cleanup
|   |-- test_image_processing.py# inpaint changes masked area only, validation
|   `-- test_e2e_flow.py        # full upload -> queue -> process -> result -> download
|-- scripts/
|   `-- download_lama.py        # checks for LaMa checkpoint, prints setup steps
|-- requirements.txt
|-- .env.example
|-- .gitignore
|-- run.py
`-- README.md
```

All styling is Tailwind utility classes. There are no `style.css`/`editor.css` files and no custom CSS: the Tailwind browser build is loaded once in `app/templates/base.html` (`<script src="https://cdn.tailwindcss.com"></script>`) and inherited by every page. The CDN build also generates classes toggled at runtime by `editor.js` (show/hide, tool states, toast colors), so there is nothing to pre-compile.

## Technology stack

- Backend: Python 3.11+, FastAPI, Jinja2 (`fastapi.templating.Jinja2Templates`), uvicorn, OpenCV (headless), Pillow, NumPy, python-multipart, itsdangerous (signed session cookies), aiofiles. `torch` is optional and installed separately (only needed for real LaMa weights).
- Frontend: HTML/Jinja2, **Tailwind CSS via CDN browser build**, Vanilla JS, HTML Canvas API, Pointer Events (mouse/pen/touch), Fetch API.
- AI: LaMa open-source inpainting model when weights + torch + saicinpainting are present; otherwise OpenCV Navier-Stokes inpainting (a real, published inpainting algorithm that genuinely reconstructs the masked area — never a fake/original-image return).

## Image quality pipeline

1. Mask: threshold at 127, dilate by `MASK_DILATION_PX` (2).
2. Square crop around the mask with context, reflect-padded (never stretched), resized to 512x512.
3. LaMa (big-lama ONNX): image RGB 0-1, mask 0/1, output 0-255.
4. Resize back and composite; feather only outside the mask (`MASK_FEATHER_PX`, 3).

Limitations: holes are filled at 512px crop resolution, so very large selections look softer. Several far-apart selections share one crop.

## Installation

```bash
python -m venv .venv          # then activate it
pip install -r requirements.txt
python scripts/download_lama.py   # about 208 MB, one time
cp .env.example .env          # Windows: copy .env.example .env
```

For local plain-HTTP development set `DEBUG=true` (or `COOKIE_SECURE=false`), otherwise the session cookie is not sent back.

Without the model, removal jobs fail and `/api/health` reports `"lama_loaded": false`. `ALLOW_OPENCV_FALLBACK=true` enables the low-quality OpenCV fallback for development only.

Set `DEBUG_PIPELINE_DIR=debug` to save the intermediate images of every job (do not leave on in production). `python scripts/regression.py` runs the image regression cases.

## Local development

```bash
python run.py
# or: uvicorn app.main:app --reload --port 8000
```

Open http://localhost:8000

- `/` landing page, `/editor` image editor (both rendered from Jinja2 templates extending `base.html`)
- `GET /api/health` server health + queue info (also reports `lama_loaded`)
- `POST /api/jobs` (multipart: `image`, `mask`) -> 201 + job_id
- `GET /api/jobs/{id}` status (session-scoped, 404 for other sessions)
- `GET /api/jobs/{id}/result` processed PNG (session-scoped)
- `/privacy`, `/terms` policy pages (same shared base template)

## CPU / GPU configuration

Set in `.env`:

```
DEBUG=true                  # local dev only; false in production
COOKIE_SECURE=false         # local HTTP dev; true behind HTTPS
LAMA_DEVICE=cpu             # or cuda
LAMA_MODEL_PATH=            # default models/lama_fp32.onnx
MASK_DILATION_PX=2          # mask growth for both backends (0 = exact strokes)
MASK_FEATHER_PX=3           # outward blend ramp (0 = hard edge)
INPAINT_RADIUS=0            # fallback NS radius; 0 = auto (6)
MAX_ACTIVE_WORKERS=1        # one inference at a time (single shared model)
MAX_WAITING_JOBS=15         # queue depth; HTTP 429 beyond this
MAX_FILE_SIZE_BYTES=15728640  # 15 MB
MAX_IMAGE_PIXELS=16777216     # ~16 MP
RETENTION_SECONDS=900         # temp-file lifetime (15 minutes)
```

Start with **one inference worker**. Increase only after benchmarking RAM/VRAM/time. Never load multiple model copies casually.

## Queue and concurrency limitations (by design)

- **One active inference worker** — one image inpainted at a time; one shared model instance.
- **Bounded waiting queue** — up to `MAX_WAITING_JOBS` (15) waiting; overflow returns HTTP 429 with: "Too many people are using the tool right now. Please try again in a little while."
- **One active job per session, enforced server-side** — the session slot is claimed atomically (`try_register_job`); concurrent/double-click/replayed requests from the same session get HTTP 409. Frontend also disables controls, but the server is authoritative. Refreshing cannot bypass it (signed HttpOnly cookie).
- **No database** — jobs/sessions in memory. On restart in-flight jobs are lost; clients get an error and can retry (frontend shows a retry message).
- **Event loop never blocked** — inference runs on the background worker thread.
- **Bounded uploads** — size cap enforced while streaming, before disk writes; unique server-generated filenames; path-traversal checks.
- **Temporary storage only** — `storage/uploads|masks|results`, deleted after 15 minutes by the cleanup thread; expired terminal jobs are also evicted.

Expected behavior with 100 simultaneous users: 1 processing, up to 15 queued, the rest promptly rejected with HTTP 429. No extra model copies, no unbounded RAM growth.

## Deployment

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1
```

Nothing else to build: templates and static JS are served directly, and Tailwind comes from the CDN. Run **one worker process** (jobs/sessions/model are in-memory in a single process). Put it behind a reverse proxy (Nginx/Cloudflare) with HTTPS so `COOKIE_SECURE=true` works.

Indicative CPU-only server sizing: 2-4 GB RAM, 2+ vCPU, small disk (temporary images only). With LaMa on GPU, add a CUDA GPU with enough VRAM for the checkpoint at your input size.

## Google AdSense

Placeholders (dashed, labelled "Advertisement", `data-ad-slot="REPLACE_WITH_ADSENSE_SLOT_ID"`, commented `<ins>` snippet with `ca-pub-XXXXXXXXXXXXXXXX`):

- Landing: below hero, between sections, near FAQ
- Editor: below the editor, below the completed result (result slot hidden until a result exists)

Never over the canvas, beside the toolbar, or near Remove Object / Download. Before applying, replace the publisher/slot IDs in each placeholder (and mirror them in `.env` `ADSENSE_*` for reference).

## Privacy and security

No database, accounts, history, or permanent storage. Unique filenames, signed HttpOnly session cookie, decoded-type/size/dimension/pixel validation, per-session + global queue limits, automatic temp deletion. See `/privacy` and `/terms`.

## Testing

```bash
pip install -r requirements.txt
python -m pytest tests/ -v
```

Coverage: landing/editor/privacy/terms pages (including Tailwind CDN present and no compiled-CSS link), health, invalid image and mask mismatch rejection, duplicate-job 409 (with worker blocked), queue-full 429 (deterministic), atomic session claim, cross-session result isolation, masked-area-only change + preserved unmasked pixels, original dimensions restored, expired-file cleanup, and the full e2e remove-and-download flow. Canvas brush/eraser/undo correctness is implemented via stroke replay at original resolution (mask coordinates always map through the displayed bounding rect).
