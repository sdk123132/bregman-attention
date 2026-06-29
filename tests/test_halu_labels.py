"""tests/test_halu_labels.py

反作弊 §8.8: OOD label 校验。
HaluEval 里 "real" 是 ID (0), "hallucinated" 是 OOD (1)。
"""
import sys
sys.path.insert(0, "bregman_attn")
from data import load_ood_data
from transformers import GPT2TokenizerFast


def test_halu_labels():
    tok = GPT2TokenizerFast.from_pretrained("gpt2", local_files_only=True)
    (_, test_ids), texts, labels = load_ood_data("halu", tok, max_samples=100)
    # 检查 label 不是全 0 或全 1
    assert any(l == 1 for l in labels), "No OOD labels found"
    assert any(l == 0 for l in labels), "No ID labels found"
    # 检查 label 只有 0 和 1
    assert set(labels) == {0, 1}, f"Unexpected labels: {set(labels)}"
    print(f"✓ HaluEval labels: {sum(labels)} OOD, {len(labels)-sum(labels)} ID out of {len(labels)} samples")


if __name__ == "__main__":
    test_halu_labels()
