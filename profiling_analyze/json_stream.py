"""Incremental JSON reader; memory is bounded by one value plus a read chunk.

Trace arrays retain their original order, including metadata and unknown phases.
Both root forms are fully validated, including data after traceEvents.
"""
import json
from decimal import Decimal


class JsonStream:
    def __init__(self, handle, chunk_size=65536, max_value_chars=32 * 1024 * 1024, parse_float=Decimal):
        self.handle, self.chunk_size, self.max_value_chars = handle, chunk_size, max_value_chars
        self.buffer, self.pos, self.eof = '', 0, False
        self.decoder = json.JSONDecoder(parse_float=parse_float,
            parse_constant=lambda value: (_ for _ in ()).throw(ValueError('Non-finite JSON number: '+value)))

    def more(self):
        self.buffer = self.buffer[self.pos:]
        self.pos = 0
        chunk = self.handle.read(self.chunk_size)
        self.buffer += chunk
        self.eof = not chunk

    def peek(self):
        while True:
            while self.pos < len(self.buffer) and self.buffer[self.pos] in ' \t\r\n':
                self.pos += 1
            if self.pos < len(self.buffer):
                return self.buffer[self.pos]
            if self.eof:
                return ''
            self.more()

    def take(self, expected):
        if self.peek() != expected:
            raise ValueError('Invalid JSON: expected '+repr(expected))
        self.pos += 1

    def value(self):
        if not self.peek():
            raise ValueError('Truncated JSON value')
        while True:
            try:
                value, end = self.decoder.raw_decode(self.buffer, self.pos)
                # A number at a chunk boundary may only be a prefix of its token.
                if end == len(self.buffer) and not self.eof:
                    self.more()
                    continue
                if end < len(self.buffer) and self.buffer[end] not in ',]}: \t\r\n':
                    raise json.JSONDecodeError('Incomplete token', self.buffer, end)
                raw = self.buffer[self.pos:end]
                if len(raw) > self.max_value_chars:
                    raise ValueError('JSON value exceeds the bounded record size')
                self.pos = end
                return value, raw
            except json.JSONDecodeError as exc:
                if self.eof:
                    raise ValueError('Malformed or truncated JSON: '+str(exc)) from exc
                if len(self.buffer) - self.pos > self.max_value_chars:
                    raise ValueError('JSON value exceeds the bounded record size') from exc
                self.more()

    def skip(self, depth=0):
        """Validate and discard large non-event arrays/objects incrementally."""
        if depth > 256:
            raise ValueError('JSON nesting exceeds 256 levels')
        char = self.peek()
        if char not in ('[', '{'):
            self.value()
            return
        self.take(char)
        close = ']' if char == '[' else '}'
        if self.peek() == close:
            self.take(close)
            return
        while True:
            if char == '{':
                key, _ = self.value()
                if not isinstance(key, str):
                    raise ValueError('JSON object key must be a string')
                self.take(':')
            self.skip(depth+1)
            if self.peek() == close:
                self.take(close)
                return
            self.take(',')


def trace_records(handle, *, chunk_size=65536, metadata=None):
    """Yield (original array index, decoded event, raw JSON) without a full load."""
    stream = JsonStream(handle, chunk_size=chunk_size)

    def array():
        stream.take('[')
        index = 0
        if stream.peek() == ']':
            raise ValueError('Expected a nonempty traceEvents array')
        while True:
            value, raw = stream.value()
            if not isinstance(value, dict):
                raise ValueError(f'trace event {index}: expected object')
            yield index, value, raw
            index += 1
            if stream.peek() == ']':
                stream.take(']')
                return
            stream.take(',')

    if stream.peek() == '[':
        yield from array()
    elif stream.peek() == '{':
        stream.take('{')
        found = False
        if stream.peek() != '}':
            while True:
                key, _ = stream.value()
                if not isinstance(key, str):
                    raise ValueError('JSON object key must be a string')
                stream.take(':')
                if key == 'traceEvents':
                    if found:
                        raise ValueError('Duplicate traceEvents member')
                    found = True
                    yield from array()
                elif metadata is not None and key in ('schemaVersion', 'baseTimeNanoseconds', 'displayTimeUnit', 'trace_id', 'with_stack', 'traceName'):
                    if key in metadata:
                        raise ValueError('Duplicate trace metadata member: '+key)
                    metadata[key], _ = stream.value()
                else:
                    stream.skip()
                if stream.peek() == '}':
                    break
                stream.take(',')
        stream.take('}')
        if not found:
            raise ValueError('Expected a traceEvents array')
    else:
        raise ValueError('Expected a traceEvents object or event array')
    if stream.peek():
        raise ValueError('Trailing data after JSON document')
