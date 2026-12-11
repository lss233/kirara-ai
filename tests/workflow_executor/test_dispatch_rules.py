import pytest

from kirara_ai.im.message import IMMessage, TextMessage
from kirara_ai.im.sender import ChatSender
from kirara_ai.ioc.container import DependencyContainer
from kirara_ai.workflow.core.dispatch import CombinedDispatchRule, RuleGroup, SimpleDispatchRule, WorkflowRegistry


@pytest.mark.parametrize("empty_first", [True, False])
@pytest.mark.parametrize(("text", "expected"), [("hello", False), ("/bot hello", True)])
def test_empty_group_does_not_override_required_group(empty_first: bool, text: str, expected: bool):
    empty = RuleGroup(rules=[])
    required = RuleGroup(rules=[SimpleDispatchRule(type="prefix", config={"prefix": "/bot"})])
    rule = CombinedDispatchRule(
        rule_id="example",
        name="Example",
        workflow_id="example",
        rule_groups=[empty, required] if empty_first else [required, empty],
    )
    container = DependencyContainer()
    message = IMMessage(ChatSender.from_c2c_chat("1", "User"), [TextMessage(text)])
    assert rule.match(message, WorkflowRegistry(container), container) is expected


def test_empty_only_group_still_matches():
    rule = CombinedDispatchRule(
        rule_id="example",
        name="Example",
        workflow_id="example",
        rule_groups=[RuleGroup(rules=[])],
    )
    container = DependencyContainer()
    message = IMMessage(ChatSender.from_c2c_chat("1", "User"), [TextMessage("hello")])
    assert rule.match(message, WorkflowRegistry(container), container)
