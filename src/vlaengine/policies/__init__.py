"""Built-in policy implementations.

Importing this package triggers auto-registration of all bundled policies
so that they are discoverable by :class:`PolicyRegistry`.
"""

# Import submodules to trigger @register_policy decorators
from vlaengine.policies import echo  # noqa: F401

# NOTE: xvla is NOT auto-imported because it has heavy optional dependencies.
# Users who need it should either:
#   1. Import it explicitly: `import vlaengine.policies.xvla`
#   2. Or it will be lazily imported by the registry when policy_type="xvla"
