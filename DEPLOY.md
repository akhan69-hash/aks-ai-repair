# Deploy checklist

Everything is already built and tested locally (pipeline fit, `pipeline.joblib`
produced, FastAPI app tested with uvicorn — 200/422/503 all verified). This
sandbox's network policy blocks modal.com and vercel.com outright, so the
steps below need to run on your own machine.

## 0. Prereqs

- Python 3.10+ and Node.js installed
- A free [Modal](https://modal.com) account
- A free [Vercel](https://vercel.com) account
- [Postman](https://www.postman.com/downloads/) desktop app (for the required screenshots)

Unzip the project, then from the project root:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## 1. (Optional) rebuild the pipeline artifact

`pipeline.joblib` is already included in the zip, built against
scikit-learn 1.8.0. If you want a fresh `built_at` timestamp or changed
`data/services.json`, rebuild it:

```bash
python3 build_pipeline.py
```

This prints the metadata (steps, sklearn_version, doc counts) plus a
sanity-check of a few sample queries — confirm scikit-learn's printed
version still matches `SKLEARN_VERSION` at the top of `modal_serve.py`.
If it doesn't, update that constant before deploying.

## 2. Test locally

```bash
uvicorn serve:app --reload
```

Open http://localhost:8000/docs and try `GET /health`, `GET /pipeline-info`,
and `POST /search` (e.g. `{"query": "my brakes are squeaking", "top_k": 3}`).

## 3. Deploy to Modal

```bash
pip install modal
modal setup          # opens a browser link to authenticate — approve it
modal deploy modal_serve.py
```

`modal deploy` prints a public URL at the end, something like:

```
https://<your-workspace>--auto-shop-pipeline-api-fastapi-app.modal.run
```

Verify it:

```bash
curl https://<that-url>/health
```

and open `https://<that-url>/docs` in a browser — that's your **API /docs URL**
for the Canvas submission.

## 4. Point the frontend at it

Edit `frontend/config.js` and replace the placeholder:

```js
const API_BASE_URL = "https://<your-workspace>--auto-shop-pipeline-api-fastapi-app.modal.run";
```

## 5. Deploy the frontend to Vercel

```bash
npm i -g vercel
cd frontend
vercel login          # opens a browser link to authenticate — approve it
vercel --prod
```

Vercel prints the production URL — that's your **Vercel URL** for the
Canvas submission. Open it and try a search to confirm it's really hitting
the Modal API (the footer at the bottom of the page shows the pipeline
metadata pulled live from `/pipeline-info` — if that footer is blank or
shows an error banner, `config.js` still has the placeholder or the Modal
URL is wrong).

## 6. Postman

1. Open Postman → Import → select `postman/collection.json` (and
   optionally `postman/environment.json`).
2. Set the `base_url` variable (collection variable, or in the imported
   environment) to your Modal URL — **no trailing slash, not localhost**.
3. Run the collection (Runner, or click through requests individually).
   Request 1's "base_url is configured to the deployed Modal URL" test is a
   guard that fails on purpose if `base_url` is still localhost or the
   placeholder — that's intentional, it's there to catch exactly the
   "Postman hitting localhost" mistake.
4. Screenshot:
   - **Request 3** ("Search - valid query") with its 200 response and
     passing tests panel.
   - **Request 4** ("Search - blank query") with its 422 response and
     passing tests panel.
   (Requests 5-7 are bonus 422 cases — screenshot them too if you want
   extra coverage, not required.)

## 7. Submit on Canvas

- Modal API URL
- API `/docs` URL
- Vercel URL
- Postman screenshots (valid 200 + invalid 422)
- The 3-5 sentence blurb (see `SUBMISSION_BLURB.md`)
- This repo/zip

Double-check right before submitting: both URLs still load (Modal apps on
the free tier can spin down but redeploying isn't needed — they cold-start
back up on the next request), and the Vercel page's footer still shows live
pipeline metadata, not an error banner.
