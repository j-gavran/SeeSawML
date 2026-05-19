# all imports for tasks should be here, so that they are registered in the registry and the cli can find them
from seesawml.models.tasks import auxiliary, classification  # noqa: F401
from seesawml.models.tasks.base import TASK_REGISTRY, Head, Task  # noqa: F401
