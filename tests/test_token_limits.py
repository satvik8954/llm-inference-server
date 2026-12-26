from types import SimpleNamespace

import pytest

from server.schemas import QueuedRequest
from worker.kv_cache import KVCacheManager

torch = pytest.importorskip("torch")


class StubTokenizer:
    bos_token = "<s>"
    pad_token_id = 0

    def apply_chat_template(self, messages, **kwargs):
        return messages[-1]["content"]

    def __call__(self, prompts, **kwargs):
        class Inputs(dict):
            def to(self, device):
                return self

        return Inputs(input_ids=torch.ones((len(prompts), 3), dtype=torch.long))

    def decode(self, tokens, **kwargs):
        return " ".join(str(int(t)) for t in tokens)


def stub_generate(input_ids, max_new_tokens, **kwargs):
    new = torch.arange(max_new_tokens).repeat(input_ids.shape[0], 1)
    return torch.cat([input_ids, new], dim=1)


@pytest.mark.asyncio
async def test_mixed_batch_respects_each_requests_max_tokens() -> None:
    from worker.model_loader import RealModel

    model = RealModel.__new__(RealModel)  # skip loading weights
    model.cache = KVCacheManager(8)
    model.device = "cpu"
    model.tokenizer = StubTokenizer()
    model.model = SimpleNamespace(generate=stub_generate)
    short, long = (
        QueuedRequest(request_id=name, prompt=name, max_tokens=limit, enqueue_time_ms=1)
        for name, limit in (("short", 10), ("long", 40))
    )

    results = await model.generate_batch([short, long])
    cached = await model.generate_batch([short])

    assert [len(r["response"].split()) for r in results] == [10, 40]
    assert cached[0]["cache_hit"] is True
    assert cached[0]["response"] == results[0]["response"]
