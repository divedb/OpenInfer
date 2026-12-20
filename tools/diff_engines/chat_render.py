"""Renders a chat template the way transformers' `apply_chat_template` does.

The environment matches transformers' `_compile_jinja_template`: an immutable
sandbox with `trim_blocks` and `lstrip_blocks`, the `loopcontrols`
extension, its `tojson` filter (no ASCII escaping, `json.dumps` keyword
arguments) and the `raise_exception` and `strftime_now` globals, and its assistant-mask
extension's `{% generation %}` block, which renders its body unchanged when no
mask is requested. `strftime_now` is fixed to the epoch so renders are
reproducible.
"""

import datetime
import json

import jinja2
import jinja2.ext
import jinja2.nodes
import jinja2.sandbox

FIXED_NOW = datetime.datetime(1970, 1, 1)


def _tojson(value, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
    return json.dumps(value, ensure_ascii=ensure_ascii, indent=indent,
                      separators=separators, sort_keys=sort_keys)


def _raise_exception(message):
    raise jinja2.exceptions.TemplateError(message)


class _GenerationBlock(jinja2.ext.Extension):
    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
        return jinja2.nodes.CallBlock(self.call_method("_render", []), [], [], body).set_lineno(lineno)

    def _render(self, caller):
        return caller()


def environment():
    env = jinja2.sandbox.ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True, extensions=[_GenerationBlock, jinja2.ext.loopcontrols])
    env.filters["tojson"] = _tojson
    env.globals["raise_exception"] = _raise_exception
    env.globals["strftime_now"] = FIXED_NOW.strftime
    return env


def render(template, messages, tools=None, add_generation_prompt=True, **kwargs):
    return environment().from_string(template).render(
        messages=messages, tools=tools, documents=None,
        add_generation_prompt=add_generation_prompt, **kwargs)
