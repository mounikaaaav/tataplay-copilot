"""Part D task 1: demonstrations of the reliable chat client (401, 404, length, no memory, rate-limit recovery)."""
import mock_llm
from llm_client import STATS, LLMError, call_llm, call_llm_full, reset_stats

HEAD = {"Authorization": "Bearer x", "Content-Type": "application/json"}

mock_llm.reset()
try:
    call_llm([{"role": "user", "content": "hi"}], api_key="")
except LLMError as e:
    print("(a) no Authorization header ->", e.status_code, "|", e)
mock_llm.reset()
try:
    call_llm([{"role": "user", "content": "hi"}], url="https://example.com/wrong")
except LLMError as e:
    print("(a) wrong URL ->", e.status_code, "|", e)
mock_llm.reset()
try:
    call_llm([])
except LLMError as e:
    print("(a) empty messages ->", e.status_code)

mock_llm.reset()
reset_stats()
text, finish = call_llm_full([{"role": "user", "content": "Tell me about set top boxes."}], max_tokens=3)
print("(b) max_tokens=3 ->", repr(text), "| finish_reason:", finish)

mock_llm.reset()
alone = call_llm([{"role": "user", "content": "What is my name?"}])
history = call_llm([{"role": "user", "content": "My name is Asha."},
                    {"role": "assistant", "content": "Nice to meet you, Asha."},
                    {"role": "user", "content": "What is my name?"}])
print("(c) alone:", alone, "| with history:", history)

mock_llm.reset()
reset_stats()
for _ in range(30):
    call_llm([{"role": "user", "content": "hello"}])
print("(d) 30 calls -> rate limits recovered:", STATS["rate_limited_recovered"], "| total posts:", mock_llm._state["calls"])
