from unittest.mock import AsyncMock, Mock
from urllib.error import HTTPError

import pytest

from scripts import voice_bench


@pytest.mark.parametrize("status", [403, 429])
async def test_bench_refusal(monkeypatch, status):
    error = HTTPError("http://localhost:7860/api/offer", status, "refused", {}, None)
    monkeypatch.setattr(voice_bench.urllib.request, "urlopen", Mock(side_effect=error))
    pc = Mock(localDescription=Mock(sdp="fake"), close=AsyncMock())
    with pytest.raises(SystemExit) as exc:
        await voice_bench.send_offer(7860, pc)
    message = str(exc.value)
    assert f"HTTP {status}" in message
    assert "TURNSTILE_DISABLED=1" in message
    assert "CALLS_PER_VISITOR_PER_DAY=0" in message
    pc.close.assert_awaited_once()
