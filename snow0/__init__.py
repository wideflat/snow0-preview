"""Our own VLA of stage 1.

The reason this package exists is this: SmolVLA is structurally coupled to a decoder-only VLM,
so there was no such thing as "swapping the backbone". What can be shared is only the idea of
"a flow-matching action expert conditioned on the VLM's feature sequence"; the implementation is written anew.
"""
