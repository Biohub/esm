# Model names
ESM3_OPEN_SMALL = "esm3_sm_open_v1"
ESM3_OPEN_SMALL_ALIAS_1 = "esm3-open-2024-03"
ESM3_OPEN_SMALL_ALIAS_2 = "esm3-sm-open-v1"
ESM3_OPEN_SMALL_ALIAS_3 = "esm3-open"
ESM3_STRUCTURE_ENCODER_V0 = "esm3_structure_encoder_v0"
ESM3_STRUCTURE_DECODER_V0 = "esm3_structure_decoder_v0"
ESM3_FUNCTION_DECODER_V0 = "esm3_function_decoder_v0"
ESMC_600M = "esmc_600m"
ESMC_300M = "esmc_300m"
ESMC_6B = "esmc_6b"
ESMFOLD2_FAST = "esmfold2-fast-2026-05"
ESMFOLD2_FAST_ALIAS = "esmfold2-fast"
ESMFOLD2 = "esmfold2-2026-05"
ESMFOLD2_CUTOFF_2025 = "esmfold2-2026-05-cutoff-2025"
ESMFOLD2_1_FAST = "esmfold2.1-fast"
ESMFOLD2_1 = "esmfold2.1"
ESMFOLD2_FAST_MODELS = frozenset({ESMFOLD2_FAST, ESMFOLD2_FAST_ALIAS, ESMFOLD2_1_FAST})

ESMFOLD2_MAX_MSA_SEQS = 16384
DEFAULT_ESMFOLD2_FAST_LM_MASK_PCT = 0.1


def is_esmfold2_fast(model_name: str | None) -> bool:
    return model_name in ESMFOLD2_FAST_MODELS


def forge_only_return_single_layer_hidden_states(model_name: str):
    return model_name.startswith("esmc-6b")


def model_is_locally_supported(x: str):
    return x in {
        ESM3_OPEN_SMALL,
        ESM3_OPEN_SMALL_ALIAS_1,
        ESM3_OPEN_SMALL_ALIAS_2,
        ESM3_OPEN_SMALL_ALIAS_3,
        ESMC_300M,
        ESMC_600M,
        ESMC_6B,
    }


def normalize_model_name(x: str):
    if x in {ESM3_OPEN_SMALL_ALIAS_1, ESM3_OPEN_SMALL_ALIAS_2, ESM3_OPEN_SMALL_ALIAS_3}:
        return ESM3_OPEN_SMALL
    return x
