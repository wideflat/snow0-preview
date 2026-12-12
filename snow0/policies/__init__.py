"""Policies of stage 1.

Keep this module empty. When `lerobot-train --policy.discover_packages_path` imports
this package, the config must already be registered, but the registration is done by
`@PreTrainedConfig.register_subclass` in the configuration module.
**That import only works in an environment where lerobot is installed**, so nothing is imported here,
to avoid dragging down `introspect`, which needs neither torch nor lerobot.
"""
