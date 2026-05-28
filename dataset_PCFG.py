import random
import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict, Tuple


@dataclass
class Sample:
    sentence: str
    tokens: List[str]
    labels: List[str]
    primary_label: str | None = None


class SimplePCFGDataset:
    POS_TYPES = ("NOUN", "PRONOUN", "VERB", "ADVERB", "ADJECTIVE", "CONJUNCTION")

    def __init__(
        self,
        n_nouns=200,
        n_verbs=120,
        n_adjectives=120,
        n_adverbs=120,
        n_pronouns=40,
        n_conjunctions=10,
        p_adjective=0.4,
        p_adverb=0.3,
        p_conjunction=0.15,
        seed=42,
    ):
        random.seed(seed)

        self.nouns = [f"noun{i}" for i in range(n_nouns)]
        self.verbs = [f"verb{i}" for i in range(n_verbs)]
        self.adjectives = [f"adj{i}" for i in range(n_adjectives)]
        self.adverbs = [f"adv{i}" for i in range(n_adverbs)]
        self.pronouns = [f"pro{i}" for i in range(n_pronouns)]
        self.conjunctions = [f"conj{i}" for i in range(n_conjunctions)]

        self.p_adjective = p_adjective
        self.p_adverb = p_adverb
        self.p_conjunction = p_conjunction

        self.vocab = self.build_vocab()

    def build_vocab(self) -> Dict[str, int]:
        vocab = {}

        for token_list in [
            self.nouns,
            self.verbs,
            self.adjectives,
            self.adverbs,
            self.pronouns,
            self.conjunctions,
        ]:
            for token in token_list:
                vocab[token] = len(vocab)

        vocab["<pad>"] = len(vocab)
        vocab["<eos>"] = len(vocab)

        return vocab

    def generate_np(self) -> Tuple[List[str], List[str]]:
        tokens = []
        labels = []

        if random.random() < 0.4:
            token = random.choice(self.pronouns)
            return [token], ["PRONOUN"]

        if random.random() < self.p_adjective:
            tokens.append(random.choice(self.adjectives))
            labels.append("ADJECTIVE")

        tokens.append(random.choice(self.nouns))
        labels.append("NOUN")

        return tokens, labels

    def generate_vp(self) -> Tuple[List[str], List[str]]:
        tokens = [random.choice(self.verbs)]
        labels = ["VERB"]

        if random.random() < 0.5:
            obj_tokens, obj_labels = self.generate_np()
            tokens.extend(obj_tokens)
            labels.extend(obj_labels)

        if random.random() < self.p_adverb:
            tokens.append(random.choice(self.adverbs))
            labels.append("ADVERB")

        return tokens, labels

    def generate_sentence(self) -> Sample:
        tokens = []
        labels = []

        subj_tokens, subj_labels = self.generate_np()
        verb_tokens, verb_labels = self.generate_vp()

        tokens.extend(subj_tokens)
        labels.extend(subj_labels)

        tokens.extend(verb_tokens)
        labels.extend(verb_labels)

        if random.random() < self.p_conjunction:
            conj = random.choice(self.conjunctions)
            tokens.append(conj)
            labels.append("CONJUNCTION")

            second_subj, second_subj_labels = self.generate_np()
            second_vp, second_vp_labels = self.generate_vp()

            tokens.extend(second_subj)
            labels.extend(second_subj_labels)

            tokens.extend(second_vp)
            labels.extend(second_vp_labels)

        return Sample(
            sentence=" ".join(tokens),
            tokens=tokens,
            labels=labels,
        )

    def generate_dataset(self, n_samples: int) -> List[Sample]:
        return [self.generate_sentence() for _ in range(n_samples)]

    def tokenize(self, tokens: List[str]) -> List[int]:
        return [self.vocab[token] for token in tokens]

    @staticmethod
    def sample_to_dict(sample: Sample) -> Dict[str, object]:
        return {
            "sentence": sample.sentence,
            "tokens": sample.tokens,
            "labels": sample.labels,
            "primary_label": sample.primary_label,
        }

    @staticmethod
    def has_label(sample: Sample, label: str) -> bool:
        return label in sample.labels

    @staticmethod
    def _split_sizes(n_items: int, train_ratio: float, val_ratio: float) -> Tuple[int, int, int]:
        train_n = int(train_ratio * n_items)
        val_n = int(val_ratio * n_items)
        test_n = n_items - train_n - val_n
        return train_n, val_n, test_n

    def generate_balanced_dataset(
        self,
        n_samples: int,
        categories: Tuple[str, ...] | List[str] | None = None,
    ) -> List[Sample]:
        if n_samples <= 0:
            raise ValueError("n_samples must be positive.")

        if categories is None:
            categories = self.POS_TYPES
        categories = tuple(categories)
        if len(categories) == 0:
            raise ValueError("categories cannot be empty.")

        base_count = n_samples // len(categories)
        remainder = n_samples % len(categories)
        target_counts = {cat: base_count for cat in categories}
        for i in range(remainder):
            target_counts[categories[i]] += 1

        samples: List[Sample] = []
        max_attempts_per_sample = 1000
        for category in categories:
            needed = target_counts[category]
            for _ in range(needed):
                found = False
                for _attempt in range(max_attempts_per_sample):
                    sample = self.generate_sentence()
                    if self.has_label(sample, category):
                        sample.primary_label = category
                        samples.append(sample)
                        found = True
                        break
                if not found:
                    raise RuntimeError(
                        f"Could not generate sample containing {category} after "
                        f"{max_attempts_per_sample} attempts."
                    )

        random.shuffle(samples)
        return samples

    def generate_split_dataset(
        self,
        n_samples: int,
        train_ratio: float = 0.8,
        val_ratio: float = 0.1,
        test_ratio: float = 0.1,
        balanced: bool = False,
        categories: Tuple[str, ...] | List[str] | None = None,
    ) -> Dict[str, List[Sample]]:
        if n_samples <= 0:
            raise ValueError("n_samples must be positive.")

        total_ratio = train_ratio + val_ratio + test_ratio
        if abs(total_ratio - 1.0) > 1e-8:
            raise ValueError("train_ratio + val_ratio + test_ratio must sum to 1.0.")

        if balanced:
            all_samples = self.generate_balanced_dataset(n_samples, categories=categories)
        else:
            all_samples = self.generate_dataset(n_samples)
            random.shuffle(all_samples)

        has_primary = all(sample.primary_label is not None for sample in all_samples)
        if has_primary:
            by_label: Dict[str, List[Sample]] = {}
            for sample in all_samples:
                label = sample.primary_label
                if label is None:
                    continue
                by_label.setdefault(label, []).append(sample)

            train_samples: List[Sample] = []
            val_samples: List[Sample] = []
            test_samples: List[Sample] = []
            for samples in by_label.values():
                random.shuffle(samples)
                train_n, val_n, _test_n = self._split_sizes(len(samples), train_ratio, val_ratio)
                train_samples.extend(samples[:train_n])
                val_samples.extend(samples[train_n:train_n + val_n])
                test_samples.extend(samples[train_n + val_n:])
        else:
            train_end = int(train_ratio * n_samples)
            val_end = train_end + int(val_ratio * n_samples)
            train_samples = all_samples[:train_end]
            val_samples = all_samples[train_end:val_end]
            test_samples = all_samples[val_end:]

        random.shuffle(train_samples)
        random.shuffle(val_samples)
        random.shuffle(test_samples)

        return {
            "train": train_samples,
            "validation": val_samples,
            "test": test_samples,
        }

    def save_split_dataset(
        self,
        split_data: Dict[str, List[Sample]],
        output_dir: str | Path,
    ) -> Dict[str, str]:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        saved_paths: Dict[str, str] = {}
        for split_name, samples in split_data.items():
            payload = []
            for sample in samples:
                item = self.sample_to_dict(sample)
                item["token_ids"] = self.tokenize(sample.tokens)
                payload.append(item)

            file_path = output_path / f"{split_name}.json"
            with file_path.open("w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)

            saved_paths[split_name] = str(file_path)

        vocab_path = output_path / "vocab.json"
        with vocab_path.open("w", encoding="utf-8") as f:
            json.dump(self.vocab, f, indent=2)
        saved_paths["vocab"] = str(vocab_path)

        return saved_paths


if __name__ == "__main__":
    dataset = SimplePCFGDataset(seed=42)
    splits = dataset.generate_split_dataset(n_samples=10000)
    output = dataset.save_split_dataset(splits, Path(__file__).resolve().parent / "pcfg_splits")
    print("Saved split dataset files:")
    for key, path in output.items():
        print(f"- {key}: {path}")
