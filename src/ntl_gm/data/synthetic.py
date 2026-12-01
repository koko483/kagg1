"""Deterministic synthetic dataset generator for offline end-to-end verification."""

from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd

from ntl_gm.constants import MODEL_TO_PROVIDER, VALID_LABELS

_TOPICS = [
    ("philosophy", "epistemology consciousness virtue ethics ontology dialectics phenomenology"),
    ("physics", "thermodynamics entanglement relativity spacetime Hamiltonian symmetry entropy"),
    ("mathematics", "topology manifold convergence eigenvalue bijection cohomology theorem"),
    ("biology", "transcription ribosome homeostasis phylogeny speciation enzyme chromatin"),
    ("cs", "complexity compiler concurrency Consensus cryptography amortization latency"),
    ("prose", "lantern harbor twilight orchard cobblestone silence horizon memory"),
]

_PROVIDER_MARKERS = {
    "OpenAI": ["Notably,", "In essence,", "Crucially,", "This distinction—", "furthermore,"],
    "Google": ["Specifically,", "To illustrate,", "As a result,", "In practice,", "consequently,"],
    "Anthropic": ["Rather than", "Consider how", "What emerges is", "At a deeper level,", "yet"],
    "Qwen": ["Fundamentally,", "From this perspective,", "Therefore,", "In summary,", "moreover,"],
    "ZAI": ["Accordingly,", "In particular,", "Hence,", "Taken together,", "likewise,"],
    "Moonshot AI": ["Intriguingly,", "Beneath the surface,", "Ultimately,", "Put differently,", "nonetheless,"],
}


def generate_synthetic_competition_data(
    n_train_prompts: int = 30,
    n_test_prompts: int = 12,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Generate synthetic (train_df, test_df, test_y_true) with realistic prompt-group structure."""
    rng = np.random.default_rng(seed)

    def _make_passage(prompt_idx: int, model_name: str, model_id: int) -> str:
        topic_name, topic_words = _TOPICS[prompt_idx % len(_TOPICS)]
        twords = topic_words.split()
        provider = MODEL_TO_PROVIDER[model_name]
        pmarkers = _PROVIDER_MARKERS[provider]

        # Subtle model-specific lexical & typographic fingerprint
        punct = ["—", ";", ":", ",", "—"][model_id % 5]
        model_token = f"nuance{model_id % 6}" if model_id % 2 == 0 else f"cadence{model_id % 7}"
        sibling_word = f"facet_{model_id}"

        sentences = []
        for s_idx in range(4):
            w1 = twords[(prompt_idx + s_idx) % len(twords)]
            w2 = twords[(prompt_idx + s_idx + 2) % len(twords)]
            pm = pmarkers[(s_idx + model_id) % len(pmarkers)]
            filler = f"topic{prompt_idx % 100}"
            sent = (
                f"{pm} the study of {w1} within {topic_name} reveals how {w2} "
                f"shapes {filler}{punct} reflecting a {model_token} and {sibling_word} "
                f"interpretation across modern discourse."
            )
            sentences.append(sent)
        return " ".join(sentences)

    train_rows = []
    for p in range(n_train_prompts):
        for mid, mname in enumerate(VALID_LABELS):
            train_rows.append(
                {
                    "id": f"tr_{p:04d}_{mid:02d}",
                    "prompt_id": f"prompt_{p:04d}",
                    "text": _make_passage(p, mname, mid),
                    "model": mname,
                }
            )
    train_df = pd.DataFrame(train_rows).sample(frac=1.0, random_state=seed).reset_index(drop=True)

    # Test set: unseen prompts with unequal class counts (simulating real test distribution)
    test_rows = []
    test_labels = []
    for p in range(n_train_prompts, n_train_prompts + n_test_prompts):
        # Randomly keep 14-18 models per prompt to simulate unequal counts & dense clusters
        n_keep = int(rng.integers(14, len(VALID_LABELS) + 1))
        chosen_mids = rng.choice(len(VALID_LABELS), size=n_keep, replace=False)
        for mid in chosen_mids:
            mname = VALID_LABELS[int(mid)]
            test_rows.append(
                {
                    "id": f"te_{p:04d}_{int(mid):02d}",
                    "text": _make_passage(p, mname, int(mid)),
                }
            )
            test_labels.append(int(mid))

    perm = rng.permutation(len(test_rows))
    test_df = pd.DataFrame([test_rows[i] for i in perm]).reset_index(drop=True)
    test_y_true = np.array([test_labels[i] for i in perm], dtype=int)
    return train_df, test_df, test_y_true
