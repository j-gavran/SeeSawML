# all imports for models should be here, so that they are registered in the registry and the cli can find them
from seesawml.models.attention.particle_attention import particle_transformer  # noqa: F401
from seesawml.models.attention.rank3_attention import candy  # noqa: F401
from seesawml.models.sets import deep_sets  # noqa: F401
