"""In-memory test doubles for Redis and Kafka clients."""

from __future__ import annotations

import json
from collections import defaultdict


class FakePipeline:
    def __init__(self, redis: "FakeRedis"):
        self.redis = redis
        self.ops: list[tuple] = []

    def __getattr__(self, name):
        def record(*args, **kwargs):
            self.ops.append((name, args, kwargs))
            return self

        return record

    def execute(self):
        return [getattr(self.redis, name)(*args, **kwargs) for name, args, kwargs in self.ops]


class FakeRedis:
    def __init__(self):
        self.kv: dict[str, str] = {}
        self.lists: dict[str, list[str]] = defaultdict(list)
        self.hashes: dict[str, dict[str, int]] = defaultdict(dict)
        self.alive = True

    def ping(self):
        if not self.alive:
            raise ConnectionError("down")
        return True

    def set(self, key, value, ex=None):
        self.kv[key] = value
        return True

    def get(self, key):
        return self.kv.get(key)

    def mget(self, keys):
        return [self.kv.get(k) for k in keys]

    def scan_iter(self, match="*", count=None):
        prefix = match.rstrip("*")
        return iter([k for k in list(self.kv) if k.startswith(prefix)])

    def delete(self, *keys):
        for key in keys:
            self.kv.pop(key, None)
            self.lists.pop(key, None)
        return len(keys)

    def expire(self, key, seconds):
        return True

    def rpush(self, key, *values):
        self.lists[key].extend(values)
        return len(self.lists[key])

    def ltrim(self, key, start, end):
        items = self.lists[key]
        n = len(items)
        start = start + n if start < 0 else start
        end = end + n if end < 0 else end
        self.lists[key] = items[max(0, start) : end + 1]
        return True

    def lrange(self, key, start, end):
        items = self.lists.get(key, [])
        return items[start:] if end == -1 else items[start : end + 1]

    def hincrby(self, key, field, amount=1):
        self.hashes[key][field] = self.hashes[key].get(field, 0) + amount
        return self.hashes[key][field]

    def hset(self, key, field=None, value=None, mapping=None):
        items = dict(mapping or {})
        if field is not None:
            items[field] = value
        self.hashes[key].update(items)
        return len(items)

    def hgetall(self, key):
        return {k: str(v) for k, v in self.hashes.get(key, {}).items()}

    def pipeline(self, transaction=True):
        return FakePipeline(self)


class FakeMessage:
    def __init__(self, value, key=b"SW-0001", topic="switch.telemetry", partition=0, offset=0):
        self._value = value if isinstance(value, bytes) else json.dumps(value).encode("utf-8")
        self._key = key
        self._topic = topic
        self._partition = partition
        self._offset = offset

    def value(self):
        return self._value

    def key(self):
        return self._key

    def topic(self):
        return self._topic

    def partition(self):
        return self._partition

    def offset(self):
        return self._offset

    def error(self):
        return None


class FakeConsumer:
    def __init__(self, messages):
        self.messages = list(messages)
        self.committed: list[int] = []
        self.seeks: list[int] = []
        self.closed = False

    def poll(self, timeout):
        return self.messages.pop(0) if self.messages else None

    def commit(self, message=None, asynchronous=True):
        self.committed.append(message.offset())

    def seek(self, partition):
        self.seeks.append(partition.offset)

    def close(self):
        self.closed = True


class FakeProducer:
    """Records produced messages; `fail_first` delivery reports an error for the first N sends."""

    def __init__(self, fail_first: int = 0):
        self.sent: list[dict] = []
        self.fail_first = fail_first
        self._pending = []

    def produce(self, topic, key=None, value=None, partition=None, headers=None, on_delivery=None):
        record = {"topic": topic, "key": key, "value": json.loads(value), "partition": partition, "headers": headers}
        self.sent.append(record)
        if on_delivery:
            err = "broker unavailable" if self.fail_first > 0 else None
            self.fail_first -= 1
            self._pending.append((on_delivery, err))

    def poll(self, timeout=0):
        pending, self._pending = self._pending, []
        for callback, err in pending:
            callback(err, None)
        return len(pending)

    def flush(self, timeout=None):
        self.poll()
        return 0
