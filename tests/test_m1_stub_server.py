"""The stub model server's reply logic (the server itself is not started)."""
from tools.stub_model_server import completion, reply_for


def test_reply_is_first_number_in_user_text():
    assert reply_for("Sam has 12 apples and 3 pears.").endswith("Answer: 12")
    assert reply_for("no numbers").endswith("Answer: none")


def test_completion_shape_is_openai_compatible_and_deterministic():
    body = {"model": "m", "messages": [{"role": "system", "content": "7"}, {"role": "user", "content": "Q: 5 + 1"}]}
    first = completion(body)
    assert first == completion(body)
    message = first["choices"][0]["message"]
    assert message["role"] == "assistant"
    assert message["content"].endswith("Answer: 5")
