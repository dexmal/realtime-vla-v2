from __future__ import annotations
import argparse
import hmac
import os
import threading
import time
import pickle
from fastapi import FastAPI
from fastapi import Request
from fastapi import Response
import uvicorn
from builders import build_model
from builders import build_optimizer
from config import load_config
import numpy as np
INFER_LOCK = threading.Lock()

def create_app(handler, endpoint: str = "/infer") -> FastAPI:
    app = FastAPI()
    # The request body is deserialized with pickle, which executes arbitrary
    # code, so an unauthenticated caller who can reach this endpoint can run
    # code on the host. When INFER_AUTH_TOKEN is set, require a matching token
    # before reading the body; leaving it unset keeps the previous behavior.
    auth_token = os.environ.get("INFER_AUTH_TOKEN")
    @app.post(endpoint)
    async def infer(request: Request) -> Response:
        if auth_token is not None:
            provided = request.headers.get("x-infer-token", "")
            if not hmac.compare_digest(provided, auth_token):
                return Response(status_code=403)
        body = await request.body()
        if not body:
            return Response(status_code=400)
        try:
            data = pickle.loads(body)
        except Exception:
            return Response(status_code=400)
        start_time = time.time()
        with INFER_LOCK:
            output = handler(data)
        infer_time = time.time() - start_time
        if isinstance(output, dict):
            result = dict(output)
            result["infer_time"] = infer_time
        else:
            result = {"action_list": output, "infer_time": infer_time}
        return Response(content=pickle.dumps(result), media_type="application/octet-stream")
    return app

class InferPipeline:
    def __init__(self, cfg):
        self._model = build_model(cfg)
        self._optimizer = build_optimizer(cfg)

    def __call__(self, request: dict) -> dict:
        raw_actions = self._model.infer_actions(request)
        optimized_actions = self._optimizer.optimize(raw_actions)
        return {
            "action_list": optimized_actions,
            "raw_action_list": raw_actions,
        }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config_cloth.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    pipeline = InferPipeline(cfg)
    app = create_app(pipeline, endpoint=cfg.server.endpoint)
    if not os.environ.get("INFER_AUTH_TOKEN"):
        print(
            "[infer_server] WARNING: INFER_AUTH_TOKEN is not set. Requests are "
            "deserialized with pickle, which executes arbitrary code, and the "
            "server accepts them without authentication. Anyone who can reach "
            f"{cfg.server.host}:{cfg.server.port} can run code on this host. Set "
            "INFER_AUTH_TOKEN and restrict the port to trusted clients."
        )
    print(f"[infer_server] listening on {cfg.server.host}:{cfg.server.port}")
    uvicorn.run(app, host=cfg.server.host, port=cfg.server.port, access_log=False)

if __name__ == "__main__":
    main()
