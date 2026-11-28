import json

import pytest

from terminal_monitor.collectors.vllm import deployment_profile


@pytest.mark.parametrize(
    'url,aliases,expected',
    [
        ('http://127.0.0.1:18080', ['flash'], True),
        ('http://127.0.0.1:8000', ['flash'], False),
        ('http://127.0.0.1:18080', ['old-27b'], False),
    ],
)
def test_configured_identity_only_attaches_to_matching_live_api(tmp_path, url, aliases, expected):
    path = tmp_path / 'deployment.json'
    profile = {'endpoint': 'http://127.0.0.1:18080/v1', 'served_model': 'flash', 'checkpoint': 'nvidia/Flash-Local'}
    path.write_text(json.dumps(profile))
    result = deployment_profile(str(path), url, aliases)
    assert result == (profile if expected else {})


@pytest.mark.parametrize('payload', ['broken json', '[]', 'null'])
def test_unavailable_profile_does_not_break_live_monitor(tmp_path, payload):
    path = tmp_path / 'deployment.json'
    assert deployment_profile(str(path), 'http://localhost:18080', ['flash']) == {}
    path.write_text(payload)
    assert deployment_profile(str(path), 'http://localhost:18080', ['flash']) == {}
