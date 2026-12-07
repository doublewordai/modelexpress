# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Transfer from a resumed SGLang loader into an existing CUDA graph's weights."""

import multiprocessing
import os
import time
from types import SimpleNamespace

import pytest
import torch

from modelexpress.engines.sglang.adapter import build_sglang_load_context
from modelexpress.engines.sglang.loader import MxModelLoader
from modelexpress.load_strategy import publish_metadata, register_tensors
from modelexpress.metadata.publish import _heartbeat_threads
from modelexpress.nixl_transfer import is_nixl_available


def _worker(value):
    load_config = SimpleNamespace(tp_rank=0)
    model_config = SimpleNamespace(model_path="snapshot-test", revision="fixed", dtype=torch.float32)
    device_config = SimpleNamespace(device="cuda", gpu_id=0)
    loader = MxModelLoader(load_config)
    loader._ctx = build_sglang_load_context(load_config, model_config, device_config)
    model = torch.nn.Linear(4, 4, bias=False, device="cuda")
    with torch.no_grad():
        model.weight.fill_(value)
    loader._ctx.tensors = {"weight": model.weight}
    return loader, model


def _donor(pipe, grpc_port, nixl_port):
    os.environ.update(MX_WORKER_GRPC_PORT=str(grpc_port), MX_METADATA_PORT=str(nixl_port))
    loader, model = _worker(7)
    ctx = loader._ctx
    try:
        assert register_tensors(model, ctx, reuse_discovered=True)
        publish_metadata(ctx)
        source_id = ctx.worker_id
        loader.before_weights_release(content_preserved=True)
        loader.after_weights_resume(content_preserved=True, restored=True, worker_host="127.0.0.1")
        assert ctx.worker_id != source_id
        deadline = time.monotonic() + 10
        while not _heartbeat_threads[ctx.worker_rank].mx_source_id:
            if time.monotonic() >= deadline:
                raise TimeoutError("restored donor did not publish")
            time.sleep(0.05)
        pipe.send(ctx.worker_id)
        assert pipe.poll(60)
        pipe.recv()
    finally:
        loader.before_weights_release(content_preserved=True)
        pipe.close()


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available() or not is_nixl_available(), reason="requires CUDA and NIXL")
def test_reload_from_resumed_donor(monkeypatch, unused_tcp_port_factory):
    """Run the actual gRPC lease, NIXL transfer and CUDA graph on one GPU."""
    port = unused_tcp_port_factory()
    monkeypatch.setenv("MX_METADATA_BACKEND", "k8s-service")
    monkeypatch.setenv("MX_K8S_SERVICE_PATTERN", f"127.0.0.1:{port}")
    monkeypatch.setenv("MX_WORKER_HOST", "127.0.0.1")
    monkeypatch.setenv("MX_TRANSFER_TIMEOUT", "10")
    monkeypatch.setenv("MX_HEARTBEAT_INTERVAL_SECS", "1")
    monkeypatch.setenv("MX_WORKER_GRPC_PORT", str(unused_tcp_port_factory()))
    monkeypatch.setenv("MX_METADATA_PORT", str(unused_tcp_port_factory()))
    mp = multiprocessing.get_context("spawn")
    receiver, sender = mp.Pipe()
    process = mp.Process(target=_donor, args=(sender, port, unused_tcp_port_factory()))
    process.start()
    sender.close()
    try:
        assert receiver.poll(30), "donor did not become ready"
        assert receiver.recv()
        loader, model = _worker(0)
        try:
            x = torch.ones(4, device="cuda")
            with torch.no_grad():
                model(x)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    output = model(x)
            loader.reload_model(model=model, model_config=loader._ctx.model_config, device_config=None)
            graph.replay()
            torch.testing.assert_close(output, torch.full_like(output, 28))
        finally:
            loader.before_weights_release(content_preserved=True)
    finally:
        if process.is_alive():
            try:
                receiver.send(None)
            except BrokenPipeError:
                pass
        receiver.close()
        process.join(15)
        if process.is_alive():
            process.terminate()
            process.join()
    assert process.exitcode == 0
