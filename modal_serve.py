"""
modal_serve.py

Deploys serve.py's FastAPI app to Modal. Ships serve.py, pipeline_def.py,
pipeline.joblib, and data/requested_services.json (the /queue endpoint's
synthetic demo data -- see that file's own _note) -- the same set tested
locally with `uvicorn serve:app --reload`.

sklearn is pinned to the EXACT version recorded in pipeline.joblib's
metadata (see build_pipeline.py's output / metadata["sklearn_version"]).
A mismatch here is one of the most common ways this kind of deployment
silently breaks: unpickling a scikit-learn estimator fit under one minor
version and running it under another can raise at load time or, worse,
succeed while behaving subtly differently.

Deploy with:

    modal deploy modal_serve.py

`modal deploy` prints the public URL when it finishes, e.g.:

    https://<your-workspace>--auto-shop-pipeline-api-fastapi-app.modal.run

Verify it with:

    curl https://<that-url>/health
    open https://<that-url>/docs
"""

import sys

import modal

# Must exactly match metadata["sklearn_version"] baked into pipeline.joblib
# by build_pipeline.py. Re-run build_pipeline.py and update this constant
# (and re-deploy) if you ever upgrade scikit-learn locally.
SKLEARN_VERSION = "1.8.0"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "fastapi==0.141.1",
        f"scikit-learn=={SKLEARN_VERSION}",
        "joblib==1.5.3",
        "pydantic==2.13.3",
        "httpx==0.28.1",
    )
    # Ship exactly the three files the assignment specifies: serve.py,
    # pipeline_def.py, pipeline.joblib. The demo queue's synthetic data
    # (data/requested_services.json) is embedded inside pipeline.joblib's
    # own bundle dict at build time (see build_pipeline.py) instead of
    # being shipped as a separate file, specifically so this list doesn't
    # grow past three. data/services.json, frontend/, postman/, etc. never
    # need to be in this image at all -- only build_pipeline.py (run
    # locally, not on Modal) touches the raw catalog.
    .add_local_file("pipeline_def.py", remote_path="/root/pipeline_def.py")
    .add_local_file("serve.py", remote_path="/root/serve.py")
    .add_local_file("pipeline.joblib", remote_path="/root/pipeline.joblib")
)

# Named "modal_app" (not "app") specifically so it can't be confused with
# the FastAPI `app` object defined inside serve.py.
modal_app = modal.App("auto-shop-pipeline-api", image=image)


@modal_app.function(min_containers=0)
@modal.asgi_app()
def fastapi_app():
    # Imported INSIDE the Modal function, not at module import time, per
    # the assignment spec -- this is what guarantees serve.py only ever
    # runs (and loads pipeline.joblib) inside the deployed container,
    # using the exact pinned scikit-learn version above, never against
    # whatever sklearn happens to be on the machine running `modal deploy`.
    sys.path.insert(0, "/root")
    from serve import app  # noqa: F401,E402

    return app
