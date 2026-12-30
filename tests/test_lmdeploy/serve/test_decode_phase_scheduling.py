# Copyright (c) OpenMMLab. All rights reserved.
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from lmdeploy.cli.serve import SubCliServe
from lmdeploy.cli.utils import FlexibleArgumentParser
from lmdeploy.messages import PytorchEngineConfig


def test_decode_phase_scheduling_reaches_served_engine(monkeypatch):
    parser = FlexibleArgumentParser()
    monkeypatch.setattr(SubCliServe, 'subparsers', parser.add_subparsers())
    SubCliServe.add_parser_api_server()
    serve = Mock()
    monkeypatch.setitem(sys.modules, 'lmdeploy.serve.openai.api_server', SimpleNamespace(serve=serve))
    base_args = ['api_server', 'test-model', '--backend', 'pytorch', '--max-batch-size', '1']
    for mode in (None, 'off', 'admission', 'align'):
        args = parser.parse_args(base_args + (['--decode-phase-scheduling', mode] if mode else []))
        args.run(args)
        assert serve.call_args.kwargs['backend_config'].decode_phase_scheduling == (
            mode or PytorchEngineConfig().decode_phase_scheduling)
    args = parser.parse_args([*base_args, '--device', 'ascend'])
    args.run(args)
    assert serve.call_args.kwargs['backend_config'].decode_phase_scheduling == 'off'
    args = parser.parse_args([*base_args, '--device', 'ascend', '--decode-phase-scheduling', 'align'])
    args.run(args)
    assert serve.call_args.kwargs['backend_config'].decode_phase_scheduling == 'align'
    with pytest.raises(SystemExit):
        parser.parse_args([*base_args, '--decode-phase-scheduling', 'invalid'])


def test_chat_build_pipe_resolves_device_phase_scheduling(monkeypatch):
    from lmdeploy.cli import chat as chat_cli

    captured = {}

    def fake_pipeline(model_path, backend_config=None, **kwargs):
        captured['backend_config'] = backend_config
        return SimpleNamespace()

    monkeypatch.setattr(chat_cli, 'pipeline', fake_pipeline)

    chat_cli.build_pipe('test-model', 'pytorch', device='cuda')
    assert captured['backend_config'].device_type == 'cuda'
    assert captured['backend_config'].decode_phase_scheduling == 'align'

    chat_cli.build_pipe('test-model', 'pytorch', device='ascend')
    assert captured['backend_config'].device_type == 'ascend'
    assert captured['backend_config'].decode_phase_scheduling == 'off'

    chat_cli.build_pipe('test-model', 'pytorch', device='ascend', decode_phase_scheduling='align')
    assert captured['backend_config'].device_type == 'ascend'
    assert captured['backend_config'].decode_phase_scheduling == 'align'

    chat_cli.build_pipe('test-model', 'pytorch', device='ascend', decode_phase_scheduling=None)
    assert captured['backend_config'].decode_phase_scheduling == 'off'
