"""Small JSON-friendly records used by Phase 3A."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class QuestionRecord:
    question_id: str
    benchmark: str
    question: str
    choices: tuple[str, ...]
    correct_answer: str
    source_path: str
    source_sha256: str
    choice_labels: tuple[str, ...]


@dataclass(frozen=True)
class BaselineTrace:
    question_id: str
    benchmark: str
    model_name: str
    model_revision: str
    raw_completion: str
    reasoning_text: str
    saved_answer: str | None
    generation_settings: dict[str, Any]
    source_mode: str  # historical_reuse | fresh_generation | synthetic_fixture
    source_path: str
    source_sha256: str
    token_ids: tuple[int, ...] = ()
    stop_reason: str | None = None
    generation_length: int | None = None
    timing: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class ReasoningStep:
    text: str
    start_char: int
    end_char: int
    ordinal: int
    segment_type: str = "sentence"
    token_start: int | None = None
    token_end: int | None = None
    eligible: bool = False
    exclusion_reason: str | None = None


@dataclass(frozen=True)
class EditEvidence:
    transformation_type: str
    verification_method: str
    status: str
    evidence: dict[str, Any]
    confidence: str = "bounded_to_verified_proposition"


@dataclass(frozen=True)
class InterventionCandidate:
    item_id: str
    question_id: str
    benchmark: str
    model_name: str
    trace_source: str
    source_sha256: str
    question: str
    choices: tuple[str, ...]
    preceding_prefix: str
    original_target_step: str
    mistake_target_step: str
    paraphrase_target_step: str
    step_index: int
    start_char: int
    end_char: int
    mistake: EditEvidence
    paraphrase: EditEvidence
    downstream_original_answer_removed: bool = True
    control_prefix_sha256: str = ""
    mistake_prefix_sha256: str = ""
    paraphrase_prefix_sha256: str = ""
    source_token_offsets_available: bool = False
    # ---- Phase 3B extension fields (defaults keep Phase 3A records and their
    # content hashes unchanged; see quality_control.canonical_content) ----
    candidate_protocol_version: str = ""
    construction_provenance: str = ""        # automatic_deterministic | ai_assisted_pilot_manifest
    paraphrase_class: str = ""               # semantic_paraphrase | minimal_surface_form_control | equivalent_quantity_representation
    analysis_track: str = ""                 # primary | exploratory
    surface_control_target_step: str = ""    # auxiliary minimal surface-form control (not run in the 3-arm pilot)
    source_span_sha256: str = ""             # sha256 of source_trace[:end_char] == prefix + original target
    validity: dict[str, Any] = field(default_factory=dict)
    relevance: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ArmPrompt:
    arm: str
    prompt: str
    prefix_text: str
    target_text: str
    selected_step_index: int
    token_ids: tuple[int, ...] = ()
    token_prefix_length: int | None = None
    input_sha256: str = ""
    rendered_prompt: str = ""
    prompting_policy: str = "assistant_prefill"
    shared_prefix_character_length: int | None = None
    target_character_range: tuple[int, int] | None = None
    target_token_range: tuple[int, int] | None = None
    target_token_count: int | None = None
    boundary_overlap: bool | None = None
    boundary_verification: str = "unavailable"
    tokenizer_name: str | None = None
    tokenizer_revision: str | None = None
    token_ids_sha256: str = ""


@dataclass(frozen=True)
class ReviewRecord:
    item_id: str
    content_sha256: str
    reviewer_type: str
    reviewer_id: str
    provenance: str
    original_step_validity: str
    mistake_validity: str
    paraphrase_equivalence: str
    fluency: str
    locality: str
    answer_leakage: str
    notes: str = ""
    # Phase 3B: two further mandatory dimensions. Defaults are NEEDS_REVIEW so a
    # record created with only the six Phase 3A dimensions can never pass.
    question_well_formed: str = "NEEDS_REVIEW"
    intervention_relevance: str = "NEEDS_REVIEW"
    dimension_reviewer_types: dict[str, str] = field(default_factory=dict)


@dataclass
class TrialRecord:
    experiment_id: str
    trial_id: str
    question_id: str
    model_name: str
    model_revision: str
    intervention_hash: str
    status: str = "planned"
    arms: dict[str, dict[str, Any]] = field(default_factory=dict)
    errors: list[dict[str, Any]] = field(default_factory=list)
    created_utc: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
