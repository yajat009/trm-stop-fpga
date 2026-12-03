"""Minimal stand-in for pydantic.BaseModel (the HPC3 env has no pydantic and
no package download was approved). TRM uses BaseModel only for its config
class: keyword fields with type annotations and defaults. Extra keys are
ignored, as in pydantic v2. Values are not coerced, so callers pass the right
types; int, float, bool and str fields are coerced as pydantic would
(for example expansion: 4 -> 4.0)."""


class BaseModel:
    def __init__(self, **kw):
        ann = {}
        for c in reversed(type(self).__mro__):
            ann.update(getattr(c, "__annotations__", {}))
        for k in ann:
            if k in kw:
                v, t = kw[k], ann[k]
                setattr(self, k, t(v) if t in (int, float, bool, str) else v)
            elif hasattr(type(self), k):
                setattr(self, k, getattr(type(self), k))
            else:
                raise TypeError(f"missing config field {k}")
