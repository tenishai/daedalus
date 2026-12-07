"""A secret said in a sentence (#316): its value is taken out before a write,
and a sentence that only talks about passwords or tokens is left as it is."""

import pytest

from daedalus.memory import secret


@pytest.mark.parametrize(
    ("text", "want"),
    [
        (
            "the password for the label printer is Tr0ub4dor&3xyz, keep it handy",
            f"the password for the label printer is {secret.MARK}, keep it handy",
        ),
        ("Password: hunter2!x", f"Password: {secret.MARK}"),
        ('my API key is "abc123def456".', f'my API key is "{secret.MARK}"'),
        ("the admin password is Tr0ub4dor!", f"the admin password is {secret.MARK}"),
        # A recorded tool call: the arguments as JSON.
        (
            '{"fact": "the stockroom door passcode is 4821"}',
            f'{{"fact": "the stockroom door passcode is {secret.MARK}"}}',
        ),
        (
            '{"user": "ops", "password": "Blue42Horse"}',
            f'{{"user": "ops", "password": "{secret.MARK}"}}',
        ),
        ("the door passcode is 482913", f"the door passcode is {secret.MARK}"),
        ("wifi password = Blue42Horse", f"wifi password = {secret.MARK}"),
    ],
)
def test_the_value_is_taken_out_and_the_sentence_stays(text, want):
    assert secret.redact(text) == want
    assert secret.redact(want) == want


@pytest.mark.parametrize(
    "text",
    [
        "is the password expired?",
        "the password is changed!",
        "the token limit is 300k/day and the budget is 200,000",
        "the token count is 4096",
        '{"max_tokens": 4096, "token": "", "pin": false}',
        "the token is expired and the ticket is INC-12345",
        "the password reset page is down again",
        "the secret is that we ship on Friday",
        "the login is https://example.com/sign-in",
        "the password is $PRINTER_PASSWORD",
        "pin the message so the token rotation date is easy to find",
        "my dog Biscuit hates the rain",
    ],
)
def test_talk_about_secrets_is_left_as_it_is(text):
    assert secret.redact(text) == text


def test_a_word_that_names_a_secret_is_seen():
    assert secret.names_a_secret("U1 said the Wi-Fi passphrase is correct horse battery")
    assert secret.names_a_secret("the API key lives in the vault")
    assert not secret.names_a_secret("U1 has a dog named Biscuit")
    assert secret.names_a_secret("rotate the tokens on Friday")
    assert not secret.names_a_secret("the keyboard shipped, and so did the monkey")
