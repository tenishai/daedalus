"""Tools opened on demand: a service's tool definitions are sent once the model opens
it, and a helper model may open some before the first call.

As in test_prompt_cache.py, a fake `litellm.acompletion` records the kwargs daedalus
sends, so what is checked is the request as the real client hands it to litellm.
Nothing reaches the network, and no model is asked anything here.
"""

import pytest

from daedalus.bundle import AgentSpec, BundleError

CLAUDE = "anthropic/claude-sonnet-4-5"
HELPER = "anthropic/claude-haiku-4-5"


def spec_of(tools: dict | None = None, model: dict | None = None) -> AgentSpec:
    return AgentSpec.model_validate(
        {"name": "x", "model": {"id": CLAUDE, **(model or {})}, "tools": tools or {}}
    )


# --- the bundle keys -------------------------------------------------------------------


def test_a_bundle_with_none_of_the_keys_defers_nothing_and_has_no_helper():
    spec = spec_of()

    assert spec.tools.defer_over is None
    assert spec.tools.services == {}
    assert spec.tools.router_timeout == 3.0
    assert spec.model.helper is None


def test_the_keys_load_and_a_service_line_is_one_line():
    spec = spec_of(
        {
            "defer_over": 10,
            "services": {"metrics": "Dashboards,\n  monitors and  time series.", "pager": None},
            "router_timeout": 0,
        },
        {"helper": HELPER},
    )

    assert spec.tools.defer_over == 10
    assert spec.tools.services == {
        "metrics": "Dashboards, monitors and time series.",
        "pager": "",
    }
    assert spec.tools.router_timeout == 0
    assert spec.model.helper == HELPER
    assert AgentSpec.model_validate(spec.model_dump()) == spec


def test_a_blank_helper_is_no_helper():
    assert spec_of(model={"helper": "  "}).model.helper is None


@pytest.mark.parametrize("tools", [{"defer_over": -1}, {"router_timeout": -0.5}])
def test_a_negative_count_or_timeout_fails_the_bundle(tools):
    with pytest.raises((BundleError, ValueError)):
        spec_of(tools)
