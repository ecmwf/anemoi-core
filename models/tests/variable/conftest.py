import pytest
import torch

from torch import nn

from anemoi.models.variable.variable_vocabular import DomainVariableMetadata
from anemoi.models.variable.variable_vocabular import VariableVocabulary
from anemoi.models.triton.utils import is_triton_available
from anemoi.utils.config import DotDict

ERA5_METADATA = {
    "2t": {
        "mars": {
            "levtype": "sfc",
            "param": "2t",
            "time": 0,
            "step": 0,
            "date": 19790101,
        }
    },
    "t_850": {
        "mars": {
            "levtype": "pl",
            "levelist": 850,
            "param": "t",
            "time": 0,
            "step": 0,
            "date": 19790101,
        }
    },
    "tp": {
        "mars": {
            "levtype": "sfc",
            "param": "tp",
            "time": 1800,
            "step": 6,
            "date": 19790101,
        }
    },
    "cos_latitude": {
        "computed_forcing": True,
        "constant_in_time": True,
    },
}


@pytest.fixture
def metadata() -> dict:
    """Provide ERA5 metadata for testing."""
    return ERA5_METADATA


@pytest.fixture
def extended_metadata(metadata: dict) -> dict:
    """Provide metadata with multiple forcings."""
    return {
        **metadata,
        "sin_latitude": {
            "computed_forcing": True,
            "constant_in_time": True,
        },
        "insolation": {
            "computed_forcing": True,
            "constant_in_time": True,
        },
    }


@pytest.fixture
def multiple_metadata() -> dict:
    """Provide metadata for multiple domains."""
    return {
        "regional_1": {
            "2t": ERA5_METADATA["2t"],
            "t_850": ERA5_METADATA["t_850"],
            "tp": ERA5_METADATA["tp"],
        },
        "regional_2": {
            "2t": ERA5_METADATA["2t"],
            "tp": ERA5_METADATA["tp"],
            "cos_latitude": ERA5_METADATA["cos_latitude"],
        },
    }


@pytest.fixture
def vocabulary(metadata: dict) -> VariableVocabulary:
    """Create a foundation vocabulary from a single dataset."""
    return VariableVocabulary.from_foundation(metadata)


@pytest.fixture
def extended_vocabulary(extended_metadata: dict) -> VariableVocabulary:
    """Create a foundation vocabulary from a single dataset."""
    return VariableVocabulary.from_foundation(extended_metadata)


@pytest.fixture
def multi_domain_vocabulary(
    multiple_metadata: dict,
) -> VariableVocabulary:
    """Create a foundation vocabulary from multiple domains."""
    return VariableVocabulary.from_datasets(multiple_metadata)


@pytest.fixture
def variables(metadata: dict) -> list[str]:
    """Return the ordered variable names."""
    return list(metadata)


@pytest.fixture
def extended_variables(extended_metadata: dict) -> list[str]:
    """Return the ordered variable names."""
    return list(extended_metadata)


@pytest.fixture
def variable_metadata(
    vocabulary: VariableVocabulary,
    variables: list[str],
) -> DomainVariableMetadata:
    """Return tensorized metadata for the selected variables."""
    return vocabulary.get_variables(variables)


@pytest.fixture
def layer_kernels() -> "layer_kernels":
    return DotDict({"Linear": nn.Linear})


@pytest.fixture
def num_heads() -> int:
    return 4


@pytest.fixture
def mlp_ratio() -> int:
    return 2


@pytest.fixture
def emb_dim() -> int:
    """Return the embedding dimension used for testing."""
    return 16


@pytest.fixture
def num_bs() -> int:
    return 1


@pytest.fixture
def num_grid() -> int:
    return 32


@pytest.fixture
def ens_dim() -> int:
    return 1


@pytest.fixture
def multistep() -> int:
    return 2


@pytest.fixture
def num_variables(variables) -> int:
    return len(variables)


@pytest.fixture
def x(variables: list[str]) -> torch.Tensor:
    """Create synthetic numerical input data."""
    return torch.randn(
        1,  # Batch
        2,  # Time
        1,  # Ensemble
        4,  # Grid
        len(variables),
    )


@pytest.fixture
def x_zeros(variables: list[str]) -> torch.Tensor:
    """Create synthetic numerical input data."""
    return torch.zeros(
        1,  # Batch
        2,  # Time
        1,  # Ensemble
        4,  # Grid
        len(variables),
    )


@pytest.fixture(
    params=[
        "scaled_dot_product_attention",
        "flash_attention",
        "triton_attention",
    ],
    ids=["sdpa", "flash", "triton"],
)
def attention_config(
    request: pytest.FixtureRequest,
) -> tuple[str, torch.device, torch.dtype]:
    """Provide supported attention backends and execution configurations."""

    attention_backend = request.param
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if attention_backend == "scaled_dot_product_attention":
        return attention_backend, device, torch.float32

    if device.type != "cuda":
        pytest.skip(f"{attention_backend} requires CUDA")

    if not torch.cuda.is_bf16_supported():
        pytest.skip(f"{attention_backend} requires BF16 support")

    if attention_backend == "triton_attention" and not is_triton_available():
        pytest.skip("Triton attention is not available")

    return attention_backend, device, torch.bfloat16
