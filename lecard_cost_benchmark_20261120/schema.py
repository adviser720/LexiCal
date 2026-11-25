"""Shared node and relation identifiers used by the LSE encoder."""

ELEMENT_TYPES = {
    "主体": 0,
    "主观方面": 1,
    "客观行为": 2,
    "危害结果": 3,
    "因果关系": 4,
    "违法性": 5,
    "责任情节": 6,
    "量刑情节": 7,
    "其他": 8,
}

NODE_TYPES = {
    "event": 0,
    "element": 1,
    "path": 2,
    "law": 3,
    "charge": 4,
    "case": 5,
}

RELATIONS = {
    "support": 0,
    "reasoning": 1,
    "apply_law": 2,
    "supports_charge": 3,
    "concludes": 4,
    "causes": 5,
    "contradicts": 6,
    "related": 7,
}
