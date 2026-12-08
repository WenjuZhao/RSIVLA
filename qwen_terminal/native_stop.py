"""End a noninteractive planner at a confirmed, newly achieved LIBERO goal."""
from contextlib import contextmanager
import json
from unittest.mock import patch


def native_marker(state, previous_step, call, message, turn):
    """Validate the real tool return against the committed environment transition."""
    from robots.libero.tools import _is_primitive_action

    if not call or previous_step is None or not _is_primitive_action(call['name']):
        return None
    if message.get('name') != call['name'] or message.get('tool_call_id') != call['id']:
        return None
    record = state.latest_record()
    if (record is None or record.step_idx != previous_step + 1
            or record.terminated is not True or record.truncated is not False
            or not isinstance(record.command, dict) or record.command.get('action') != call['name']):
        return None
    try:
        result = json.loads(message['content'])
    except (ValueError, KeyError, TypeError):
        return None
    if (not isinstance(result, dict) or type(result.get('step')) is not int
            or result['step'] != record.step_idx or result.get('terminated') is not True
            or result.get('truncated') is not False or result.get('error')
            or not isinstance(record.result, dict) or record.result.get('error')
            or any(step.terminated or step.truncated for step in state.records()[:-1])):
        return None
    return {'source': 'host_native_termination', 'status': 'success', 'step': record.step_idx,
            'tool': call['name'], 'tool_call_id': call['id'], 'request': turn}


@contextmanager
def native_stop(api):
    original_solve = api.ApiAgentLoop._solve

    async def solve(planner, *, toolkit, **kwargs):
        if kwargs.get('input_queue') is not None:
            return await original_solve(planner, toolkit=toolkit, **kwargs)

        class NativeObserver(api._ApiRunObserver):
            def observe_response(self, response, usage, **options):
                super().observe_response(response, usage, **options)
                calls = [b for b in self.messages[-1]['content'] if b['type'] == 'tool_use']
                self.single_call = calls[0] if len(calls) == 1 else None
                self.previous_step = toolkit.state.latest_step

            def observe_tool(self, event, usage):
                completed = super().observe_tool(event, usage)
                if completed and self.finish_result is None and not getattr(event.part, 'is_error', False):
                    marker = native_marker(toolkit.state, self.previous_step, self.single_call,
                                           self.messages[-1], self.turns)
                    if marker is not None:
                        self.finish_result = marker
                        api.logger.info("Host ended planner at native success: %s", marker)
                return completed

        with patch.object(api, '_ApiRunObserver', NativeObserver):
            return await original_solve(planner, toolkit=toolkit, **kwargs)

    with patch.object(api.ApiAgentLoop, '_solve', solve):
        yield
