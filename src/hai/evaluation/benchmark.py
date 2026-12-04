from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

import yaml

from hai.data.pipeline import _repo_path, sha256_file, write_jsonl
from hai.experts.protocol import SymbolicExpert, core_experts, infer_formal_spec
from hai.symbolic.reasoning import (
    deterministic_bfs,
    evaluate_boolean,
    exact_arithmetic,
    solve_integer_constraints,
    solve_linear_equation_text,
)
from hai.verification.layer import verify_candidate, verify_inference_result


class BenchmarkError(ValueError):
    """Raised when benchmark generation or verification fails closed."""


_POS_ADJS = (
    "generous",
    "patient",
    "insightful",
    "reliable",
    "curious",
    "cheerful",
    "thoughtful",
    "dedicated",
    "helpful",
    "steadfast",
    "creative",
    "honest",
)
_NEG_ADJS = (
    "reckless",
    "hostile",
    "careless",
    "deceptive",
    "gloomy",
    "impatient",
    "arrogant",
    "negligent",
    "harsh",
    "cynical",
    "stubborn",
    "unruly",
)
_SUBJECTS = (
    "the engineer",
    "our mentor",
    "the archivist",
    "a volunteer",
    "the botanist",
    "an apprentice",
    "the coordinator",
    "our neighbor",
)
_POS_ACTIONS = (
    "shared clear notes during the review",
    "helped resolve the difficult scheduling conflict",
    "offered calm encouragement to every teammate",
    "carefully verified the laboratory measurements",
    "welcomed new visitors with genuine warmth",
    "protected the shared workspace from errors",
)
_NEG_ACTIONS = (
    "ignored every warning during the inspection",
    "disrupted the meeting with rude remarks",
    "abandoned the team before the deadline",
    "refused to document the broken procedure",
    "damaged the shared equipment through haste",
    "dismissed honest questions without listening",
)
_STORY_NAMES = ("Maya", "Liam", "Nora", "Owen", "Priya", "Tariq", "Elena", "Julian")
_STORY_ITEMS = ("compass", "lantern", "notebook", "satchel", "telescope", "keycard")
_STORY_LOCATIONS = (
    "library",
    "greenhouse",
    "observatory",
    "workshop",
    "courtyard",
    "boathouse",
    "studio",
    "cellar",
)
_DISJOINT_PHRASE_CATEGORIES = frozenset(
    {"language_classification", "story_comprehension", "word_problems"}
)

_POS_ADJS_V3 = (
    "generous",
    "patient",
    "insightful",
    "reliable",
    "curious",
    "cheerful",
    "thoughtful",
    "dedicated",
    "helpful",
    "steadfast",
    "creative",
    "honest",
    "attentive",
    "courageous",
    "diligent",
    "friendly",
    "graceful",
    "kindly",
    "resourceful",
    "sincere",
    "supportive",
    "thorough",
)
_NEG_ADJS_V3 = (
    "reckless",
    "hostile",
    "careless",
    "deceptive",
    "gloomy",
    "impatient",
    "arrogant",
    "negligent",
    "harsh",
    "cynical",
    "stubborn",
    "unruly",
    "abrasive",
    "bitter",
    "callous",
    "defiant",
    "evasive",
    "grumpy",
    "irritable",
    "resentful",
    "selfish",
    "spiteful",
)
_SUBJECTS_V3 = (
    "the engineer",
    "our mentor",
    "the archivist",
    "a volunteer",
    "the botanist",
    "an apprentice",
    "the coordinator",
    "our neighbor",
    "the technician",
    "a researcher",
    "the curator",
    "our colleague",
)
_POS_ACTIONS_V3 = (
    "shared clear notes during the review",
    "helped resolve the difficult scheduling conflict",
    "offered calm encouragement to every teammate",
    "carefully verified the laboratory measurements",
    "welcomed new visitors with genuine warmth",
    "protected the shared workspace from errors",
    "organized the reference binders for the group",
    "checked every safety gauge before departure",
    "celebrated the progress of the junior staff",
    "listened carefully to every practical suggestion",
    "guided the newcomers through the morning checklist",
    "prepared accurate summaries ahead of schedule",
    "repaired the damaged instruments with patience",
    "thanked the crew after the long inspection",
)
_NEG_ACTIONS_V3 = (
    "ignored every warning during the inspection",
    "disrupted the meeting with rude remarks",
    "abandoned the team before the deadline",
    "refused to document the broken procedure",
    "damaged the shared equipment through haste",
    "dismissed honest questions without listening",
    "blamed the junior assistants for the delay",
    "left the calibration logs incomplete on purpose",
    "mocked the safety rules in front of visitors",
    "hid the missing tools inside an unmarked crate",
    "walked away while the alarm continued ringing",
    "rejected every reasonable compromise immediately",
    "scattered unverified drafts across the bench",
    "interrupted the briefing with angry complaints",
)
_NEUTRAL_CLAUSES_V3 = (
    "under the afternoon skylight",
    "during the Tuesday inventory",
    "before the evening shift change",
    "beside the main workbench",
    "near the north supply cabinet",
    "across the quiet hallway",
    "after the rainstorm cleared",
    "along the upper gallery",
)
_STORY_NAMES_V3 = (
    "Maya",
    "Liam",
    "Nora",
    "Owen",
    "Priya",
    "Tariq",
    "Elena",
    "Julian",
    "Soren",
    "Hannah",
    "Mateo",
    "Clara",
)
_STORY_ITEMS_V3 = (
    "compass",
    "lantern",
    "notebook",
    "satchel",
    "telescope",
    "keycard",
    "chronometer",
    "blueprints",
    "barometer",
    "thermometer",
)
_STORY_LOCATIONS_V3 = (
    "library",
    "greenhouse",
    "observatory",
    "workshop",
    "courtyard",
    "boathouse",
    "studio",
    "cellar",
    "atrium",
    "archive",
)


def load_benchmark_config(path: Path) -> dict:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or not isinstance(config.get("categories"), dict):
        raise BenchmarkError("benchmark config must contain categories")
    enabled = [name for name, active in config["categories"].items() if active]
    if not enabled or not isinstance(config.get("split_seed"), int):
        raise BenchmarkError("benchmark config needs enabled categories and integer split_seed")
    config["samples_per_category"] = int(config.get("samples_per_category", 12))
    if config["samples_per_category"] < 1 or config["samples_per_category"] > 1000:
        raise BenchmarkError("samples_per_category must be between 1 and 1000")
    for split_key in (
        "train_samples_per_category",
        "validation_samples_per_category",
        "test_samples_per_category",
    ):
        val = int(config.get(split_key, config["samples_per_category"]))
        if val < 1 or val > 1000:
            raise BenchmarkError(f"{split_key} must be between 1 and 1000")
        config[split_key] = val
    config["version"] = int(config.get("version", 1))
    return config


def _record(
    benchmark_id: str,
    category: str,
    split: str,
    index: int,
    prompt: str,
    answer: object,
    difficulty: str,
    extra: dict | None = None,
) -> dict:
    row = {
        "id": f"{benchmark_id}:{split}:{category}:{index:04d}",
        "category": category,
        "difficulty": difficulty,
        "prompt": prompt,
        "answer": answer,
    }
    if extra:
        row.update(extra)
    return row


def _make_record_v1(
    benchmark_id: str, category: str, split: str, index: int, rng: random.Random
) -> dict:
    if category == "arithmetic":
        a, b, c = rng.randint(1, 20), rng.randint(1, 20), rng.randint(1, 9)
        return _record(
            benchmark_id, category, split, index, f"{a} + {b} * {c}", str(a + b * c), "easy"
        )
    if category == "linear_equations":
        a, x, b = rng.randint(1, 9), rng.randint(-9, 9), rng.randint(-9, 9)
        return _record(
            benchmark_id, category, split, index, f"{a}*x {b:+d} = {a * x + b}", str(x), "medium"
        )
    if category == "boolean_logic":
        left, right = bool(rng.randint(0, 1)), bool(rng.randint(0, 1))
        prompt = f"{str(left)} and not {str(right)}"
        return _record(benchmark_id, category, split, index, prompt, left and not right, "easy")
    if category == "constraints":
        minimum = rng.randint(1, 15)
        maximum = rng.randint(minimum, 20)
        answer = list(range(minimum, maximum + 1))
        return _record(
            benchmark_id, category, split, index, f"{minimum} <= x <= {maximum}", answer, "medium"
        )
    if category == "graph_paths":
        length = rng.randint(2, 5)
        path = [f"n{index}_{part}" for part in range(length)]
        middle = ",".join(path[1:-1]) or "none"
        return _record(
            benchmark_id,
            category,
            split,
            index,
            f"path {path[0]} to {path[-1]} via {middle}",
            path,
            "medium",
        )
    if category == "deterministic_sequences":
        start, step = rng.randint(0, 20), rng.randint(1, 9)
        sequence = [start + step * offset for offset in range(4)]
        return _record(
            benchmark_id,
            category,
            split,
            index,
            ", ".join(map(str, sequence)) + ", ?",
            start + 4 * step,
            "easy",
        )
    if category == "language_classification":
        positive = rng.randint(0, 1) == 1
        text = "bright kind helpful" if positive else "dark harsh harmful"
        return _record(
            benchmark_id,
            category,
            split,
            index,
            text,
            "positive" if positive else "negative",
            "easy",
        )
    raise BenchmarkError(f"unsupported benchmark category: {category}")


def _make_record_v2(
    benchmark_id: str,
    category: str,
    split: str,
    index: int,
    rng: random.Random,
    seen_prompts: set[str],
) -> dict:
    if category in {
        "arithmetic",
        "linear_equations",
        "boolean_logic",
        "constraints",
        "deterministic_sequences",
    }:
        return _make_record_v1(benchmark_id, category, split, index, rng)

    if category == "graph_paths":
        # Multi-edge DAG with distractor dead-end branch requiring BFS shortest path
        s = f"g{index}_0"
        m1 = f"g{index}_1"
        m2 = f"g{index}_2"
        d1 = f"g{index}_d1"
        g = f"g{index}_goal"
        if index % 2 == 0:
            edges = f"{s}->{d1},{s}->{m1},{d1}->{m2},{m1}->{g},{m2}->{g}"
            answer = [s, m1, g]
        else:
            edges = f"{s}->{d1},{s}->{m1},{m1}->{m2},{m2}->{g}"
            answer = [s, m1, m2, g]
        return _record(
            benchmark_id,
            category,
            split,
            index,
            f"edges: {edges}; path {s} to {g}",
            answer,
            "medium",
        )

    if category == "language_classification":
        # Partition adjective/action vocab by split to ensure disjoint phrasing across splits.
        split_offset = {"train": 0, "validation": 1, "test": 2}[split]
        pos_pool = [a for i, a in enumerate(_POS_ADJS) if i % 3 == split_offset] or list(_POS_ADJS)
        neg_pool = [a for i, a in enumerate(_NEG_ADJS) if i % 3 == split_offset] or list(_NEG_ADJS)
        positive = (index % 2 == 0) if split == "train" else (rng.randint(0, 1) == 1)
        for _ in range(128):
            subj = rng.choice(_SUBJECTS)
            loc = rng.choice(_STORY_LOCATIONS)
            if positive:
                a1, a2 = rng.sample(pos_pool, k=min(2, len(pos_pool)))
                act = rng.choice(_POS_ACTIONS)
                text = f"Inside the {loc}, {subj} was {a1} and {a2}, and {act}."
                label = "positive"
            else:
                a1, a2 = rng.sample(neg_pool, k=min(2, len(neg_pool)))
                act = rng.choice(_NEG_ACTIONS)
                text = f"Inside the {loc}, {subj} was {a1} and {a2}, and {act}."
                label = "negative"
            if text not in seen_prompts:
                seen_prompts.add(text)
                return _record(benchmark_id, category, split, index, text, label, "medium")
        raise BenchmarkError("could not sample unique language_classification prompt")

    if category == "story_comprehension":
        for _ in range(128):
            p1, p2 = rng.sample(_STORY_NAMES, k=2)
            item1, item2 = rng.sample(_STORY_ITEMS, k=2)
            loc1, loc2, loc3 = rng.sample(_STORY_LOCATIONS, k=3)
            ask_first = rng.randint(0, 1) == 0
            target_person = p1 if ask_first else p2
            target_item = item1 if ask_first else item2
            target_loc = loc1 if ask_first else loc2
            opts = [loc1, loc2, loc3]
            rng.shuffle(opts)
            prompt = (
                f"Story: {p1} walked to the {loc1} and left the {item1} there. "
                f"Later {p2} carried the {item2} into the {loc2} while avoiding the {loc3}. "
                f"Question: Where did {target_person} leave the {target_item}? "
                f"Options: {', '.join(opts)}"
            )
            if prompt not in seen_prompts:
                seen_prompts.add(prompt)
                return _record(
                    benchmark_id, category, split, index, prompt, target_loc, "medium"
                )
        raise BenchmarkError("could not sample unique story_comprehension prompt")

    if category == "word_problems":
        kind = index % 4
        nouns = ("notebooks", "apples", "sensors", "crates", "stickers", "bolts", "packets")
        for _ in range(128):
            extra: dict | None = None
            actor = rng.choice(_STORY_NAMES)
            noun = rng.choice(nouns)
            if kind == 0:
                packs = rng.randint(2, 12)
                each = rng.randint(3, 14)
                gave = rng.randint(1, packs * each - 1)
                ans = str(packs * each - gave)
                prompt = (
                    f"{actor} bought {packs} boxes with {each} {noun} "
                    f"in each box and gave {gave} {noun} away. How many {noun} remain?"
                )
                if split == "train":
                    extra = {
                        "formal_target": {
                            "op": "arithmetic",
                            "formal_expr": f"{packs} * {each} - {gave}",
                        }
                    }
            elif kind == 1:
                a = rng.randint(2, 9)
                x = rng.randint(2, 15)
                b = rng.randint(1, 20)
                c = a * x + b
                ans = str(x)
                prompt = (
                    f"{actor} notes that multiplying an unknown number by {a} and adding {b} "
                    f"gives {c}. What is the unknown number?"
                )
                if split == "train":
                    extra = {
                        "formal_target": {
                            "op": "linear_equations",
                            "formal_expr": f"{a}*x +{b} = {c}",
                        }
                    }
            elif kind == 2:
                km_val = rng.randint(2, 40)
                ans = str(km_val * 1000)
                prompt = (
                    f"{actor} surveys a trail measuring {km_val} kilometers long. "
                    f"How many meters is that?"
                )
                if split == "train":
                    extra = {
                        "formal_target": {
                            "op": "unit_conversion",
                            "formal_expr": f"convert {km_val} km to m",
                        }
                    }
            else:
                day_offset = rng.randint(3, 28)
                base_day = rng.randint(1, 22)
                month = rng.randint(1, 9)
                base_date = f"2026-{month:02d}-{base_day:02d}"
                from hai.symbolic.reasoning import date_add_days

                ans = date_add_days(base_date, day_offset).value
                prompt = (
                    f"{actor} schedules a project starting on {base_date} that runs for "
                    f"{day_offset} days. What is the completion date?"
                )
                if split == "train":
                    extra = {
                        "formal_target": {
                            "op": "date_arithmetic",
                            "formal_expr": f"{base_date} + {day_offset} days",
                        }
                    }
            if prompt not in seen_prompts:
                seen_prompts.add(prompt)
                return _record(
                    benchmark_id, category, split, index, prompt, ans, "hard", extra=extra
                )
        raise BenchmarkError("could not sample unique word_problems prompt")

    raise BenchmarkError(f"unsupported benchmark category: {category}")


def _make_record_v3(
    benchmark_id: str,
    category: str,
    split: str,
    index: int,
    rng: random.Random,
    seen_prompts: set[str],
) -> dict:
    if category in {
        "arithmetic",
        "linear_equations",
        "boolean_logic",
        "constraints",
        "deterministic_sequences",
        "graph_paths",
    }:
        return _make_record_v2(benchmark_id, category, split, index, rng, seen_prompts)

    if category == "language_classification":
        positive = (index % 2 == 0) if split == "train" else (rng.randint(0, 1) == 1)
        for _ in range(512):
            subj = rng.choice(_SUBJECTS_V3)
            loc = rng.choice(_STORY_LOCATIONS_V3)
            clause = rng.choice(_NEUTRAL_CLAUSES_V3)
            template_idx = rng.randrange(4)
            if positive:
                a1, a2 = rng.sample(_POS_ADJS_V3, k=2)
                act = rng.choice(_POS_ACTIONS_V3)
                label = "positive"
            else:
                a1, a2 = rng.sample(_NEG_ADJS_V3, k=2)
                act = rng.choice(_NEG_ACTIONS_V3)
                label = "negative"

            if template_idx == 0:
                text = f"Inside the {loc}, {subj} was {a1} and {a2}, and {act}."
            elif template_idx == 1:
                text = f"Throughout the {loc} {clause}, {subj} remained {a1} yet {a2} and {act}."
            elif template_idx == 2:
                text = (
                    f"{subj.capitalize()} worked inside the {loc} {clause}, "
                    f"looking {a1} and {a2}, and {act}."
                )
            else:
                text = (
                    f"At the {loc}, observers noted {subj} appeared "
                    f"{a1} and {a2} after they {act}."
                )
            if text not in seen_prompts:
                seen_prompts.add(text)
                return _record(benchmark_id, category, split, index, text, label, "medium")
        raise BenchmarkError("could not sample unique v3 language_classification prompt")

    if category == "story_comprehension":
        for _ in range(512):
            p1, p2 = rng.sample(_STORY_NAMES_V3, k=2)
            item1, item2 = rng.sample(_STORY_ITEMS_V3, k=2)
            loc1, loc2, loc3 = rng.sample(_STORY_LOCATIONS_V3, k=3)
            ask_first = rng.randint(0, 1) == 0
            target_person = p1 if ask_first else p2
            target_item = item1 if ask_first else item2
            target_loc = loc1 if ask_first else loc2
            opts = [loc1, loc2, loc3]
            rng.shuffle(opts)
            phrasing = rng.randrange(3)
            if phrasing == 0:
                prompt = (
                    f"Story: {p1} walked to the {loc1} and left the {item1} there. "
                    f"Later {p2} carried the {item2} into the {loc2} "
                    f"while staying away from the {loc3}. "
                    f"Question: Where did {target_person} leave the {target_item}? "
                    f"Options: {', '.join(opts)}"
                )
            elif phrasing == 1:
                prompt = (
                    f"Story: Inside the {loc1}, {p1} placed the {item1} on a shelf. "
                    f"Soon afterward, {p2} stored the {item2} inside the {loc2} "
                    f"instead of going near the distant {loc3}. "
                    f"Question: Where did {target_person} place the {target_item}? "
                    f"Options: {', '.join(opts)}"
                )
            else:
                prompt = (
                    f"Story: Early in the morning, {p1} visited the {loc1} "
                    f"and dropped off the {item1}. "
                    f"By noon, {p2} brought the {item2} to the {loc2} "
                    f"while avoiding the crowded {loc3}. "
                    f"Question: Where did {target_person} put the {target_item}? "
                    f"Options: {', '.join(opts)}"
                )
            if prompt not in seen_prompts:
                seen_prompts.add(prompt)
                return _record(
                    benchmark_id, category, split, index, prompt, target_loc, "medium"
                )
        raise BenchmarkError("could not sample unique v3 story_comprehension prompt")

    if category == "word_problems":
        kind = index % 4
        phrasing = (index // 4) % 4
        nouns = (
            "notebooks",
            "apples",
            "sensors",
            "crates",
            "stickers",
            "bolts",
            "packets",
            "folders",
            "beakers",
            "lanterns",
        )
        for _ in range(512):
            extra: dict | None = None
            actor = rng.choice(_STORY_NAMES_V3)
            noun = rng.choice(nouns)
            if kind == 0:
                packs = rng.randint(2, 14)
                each = rng.randint(3, 15)
                if phrasing < 2:
                    gave = rng.randint(1, packs * each - 1)
                    ans = str(packs * each - gave)
                    formal_op = "arithmetic"
                    formal_expr = f"{packs} * {each} - {gave}"
                    if phrasing == 0:
                        prompt = (
                            f"{actor} bought {packs} boxes with {each} {noun} "
                            f"in each box and gave {gave} {noun} away. How many {noun} remain?"
                        )
                    else:
                        prompt = (
                            f"{actor} packed {packs} crates holding {each} {noun} per crate, "
                            f"then used {gave} {noun} during setup. How many {noun} are left?"
                        )
                else:
                    extra_n = rng.randint(2, 24)
                    ans = str(packs * each + extra_n)
                    formal_op = "arithmetic"
                    formal_expr = f"{packs} * {each} + {extra_n}"
                    if phrasing == 2:
                        prompt = (
                            f"{actor} arranged {packs} shelves with {each} {noun} on each shelf "
                            f"and received {extra_n} more {noun}. "
                            f"How many {noun} are there in total?"
                        )
                    else:
                        prompt = (
                            f"{actor} collected {packs} bundles containing {each} {noun} apiece, "
                            f"plus {extra_n} spare {noun} from storage. "
                            f"What is the total count of {noun}?"
                        )
            elif kind == 1:
                a = rng.randint(2, 9)
                x = rng.randint(4, 15)
                b = rng.randint(1, min(20, a * x - 1))
                ans = str(x)
                formal_op = "linear_equations"
                if phrasing < 2:
                    c = a * x + b
                    formal_expr = f"{a}*x + {b} = {c}"
                    if phrasing == 0:
                        prompt = (
                            f"{actor} notes that multiplying an unknown number by {a} "
                            f"and adding {b} gives {c}. What is the unknown number?"
                        )
                    else:
                        prompt = (
                            f"In {actor}'s log, {a} times a hidden value plus {b} equals {c}. "
                            f"What is that hidden value?"
                        )
                else:
                    c = a * x - b
                    formal_expr = f"{a}*x - {b} = {c}"
                    if phrasing == 2:
                        prompt = (
                            f"{actor} finds that multiplying an unknown quantity by {a} "
                            f"and subtracting {b} leaves {c}. What is the unknown quantity?"
                        )
                    else:
                        prompt = (
                            f"When {actor} takes {a} times a secret number minus {b}, "
                            f"the result is {c}. What is the secret number?"
                        )
            elif kind == 2:
                formal_op = "unit_conversion"
                if phrasing == 0:
                    val = rng.randint(2, 45)
                    ans = str(val * 1000)
                    formal_expr = f"convert {val} km to m"
                    prompt = (
                        f"{actor} surveys a trail measuring {val} kilometers long. "
                        f"How many meters is that?"
                    )
                elif phrasing == 1:
                    val = rng.randint(2, 35)
                    ans = str(val * 1000)
                    formal_expr = f"convert {val} kg to g"
                    prompt = (
                        f"{actor} weighs a parcel at {val} kilograms on the scale. "
                        f"How many grams does it weigh?"
                    )
                elif phrasing == 2:
                    val = rng.randint(2, 18)
                    ans = str(val * 60)
                    formal_expr = f"convert {val} h to min"
                    prompt = (
                        f"{actor} records an experiment lasting {val} hours. "
                        f"How many minutes did it run?"
                    )
                else:
                    val = rng.randint(2, 50)
                    ans = str(val * 100)
                    formal_expr = f"convert {val} m to cm"
                    prompt = (
                        f"{actor} cuts a cable that is {val} meters in length. "
                        f"What is its length in centimeters?"
                    )
            else:
                from hai.symbolic.reasoning import date_add_days

                day_offset = rng.randint(3, 25)
                base_day = rng.randint(1, 22)
                month = rng.randint(2, 9)
                base_date = f"2026-{month:02d}-{base_day:02d}"
                formal_op = "date_arithmetic"
                if phrasing < 2:
                    ans = date_add_days(base_date, day_offset).value
                    formal_expr = f"{base_date} + {day_offset} days"
                    if phrasing == 0:
                        prompt = (
                            f"{actor} schedules a project starting on {base_date} that runs for "
                            f"{day_offset} days. What is the completion date?"
                        )
                    else:
                        prompt = (
                            f"A calibration check booked for {base_date} is postponed "
                            f"by {day_offset} days. On what date will {actor} run it?"
                        )
                else:
                    ans = date_add_days(base_date, -day_offset).value
                    formal_expr = f"{base_date} - {day_offset} days"
                    if phrasing == 2:
                        prompt = (
                            f"{actor} must submit a draft {day_offset} days before {base_date}. "
                            f"What is the submission date?"
                        )
                    else:
                        prompt = (
                            f"Counting back {day_offset} days earlier than {base_date}, "
                            f"what date does {actor} record?"
                        )

            if split == "train":
                extra = {
                    "formal_target": {
                        "op": formal_op,
                        "formal_expr": formal_expr,
                    }
                }
            if prompt not in seen_prompts:
                seen_prompts.add(prompt)
                return _record(
                    benchmark_id, category, split, index, prompt, ans, "hard", extra=extra
                )
        raise BenchmarkError("could not sample unique v3 word_problems prompt")

    raise BenchmarkError(f"unsupported benchmark category: {category}")


def _manifest_path(root: Path, config: dict) -> Path:
    return root / "data" / "manifests" / f"{config.get('id', 'core-objective-v1')}.yaml"


def generate_benchmark(config_path: Path, root: Path) -> dict:
    config = load_benchmark_config(config_path)
    benchmark_id = config.get("id", "core-objective-v1")
    version = int(config.get("version", 1))
    output_dir = root / "data" / "benchmarks" / benchmark_id
    manifest_path = root / "data" / "manifests" / f"{benchmark_id}.yaml"
    if output_dir.exists() or manifest_path.exists():
        raise BenchmarkError("refusing to overwrite an existing benchmark")
    enabled = [name for name, active in config["categories"].items() if active]
    files: dict[str, dict] = {}
    split_samples_per_category: dict[str, int] = {}
    seen_prompts: set[str] = set()
    for split_index, split in enumerate(("train", "validation", "test")):
        split_count = int(
            config.get(f"{split}_samples_per_category", config["samples_per_category"])
        )
        split_samples_per_category[split] = split_count
        records = []
        for category_index, category in enumerate(enabled):
            seed = config["split_seed"] + split_index * 100_000 + category_index * 1_000
            rng = random.Random(seed)
            for index in range(split_count):
                if version >= 3:
                    records.append(
                        _make_record_v3(
                            benchmark_id, category, split, index, rng, seen_prompts
                        )
                    )
                elif version >= 2:
                    records.append(
                        _make_record_v2(
                            benchmark_id, category, split, index, rng, seen_prompts
                        )
                    )
                else:
                    records.append(
                        _make_record_v1(benchmark_id, category, split, index, rng)
                    )
        path = output_dir / f"{split}.jsonl"
        file_hash = write_jsonl(records, path)
        files[split] = {
            "path": str(path.relative_to(root)),
            "sha256": file_hash,
            "records": len(records),
        }
    manifest = {
        "benchmark_id": benchmark_id,
        "version": version,
        "generator": "hai.evaluation.benchmark",
        "split_seed": config["split_seed"],
        "categories": enabled,
        "samples_per_category": config["samples_per_category"],
        "split_samples_per_category": split_samples_per_category,
        "splits": files,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    return manifest


def _read_records(root: Path, manifest: dict, split: str) -> list[dict]:
    details = manifest["splits"].get(split)
    if not isinstance(details, dict):
        raise BenchmarkError(f"manifest has no {split} split")
    path = _repo_path(root, details.get("path"), f"benchmark {split}")
    if sha256_file(path) != details.get("sha256"):
        raise BenchmarkError(f"benchmark {split} checksum verification failed")
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def verify_benchmark(config_path: Path, root: Path) -> dict:
    config = load_benchmark_config(config_path)
    manifest_path = _manifest_path(root, config)
    if not manifest_path.is_file():
        raise BenchmarkError("benchmark manifest does not exist; generate first")
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise BenchmarkError("benchmark manifest must be a YAML mapping")
    split_records = {
        split: _read_records(root, manifest, split) for split in ("train", "validation", "test")
    }
    ids = [record["id"] for records in split_records.values() for record in records]
    if len(ids) != len(set(ids)):
        raise BenchmarkError("benchmark IDs overlap across splits")
    expected_categories = set(manifest["categories"])
    for split, records in split_records.items():
        if {record.get("category") for record in records} != expected_categories:
            raise BenchmarkError(f"{split} does not contain every configured category")

    if int(manifest.get("version", 1)) >= 2:
        for cat in _DISJOINT_PHRASE_CATEGORIES & expected_categories:
            split_prompts = {
                split: {
                    rec["prompt"] for rec in recs if rec["category"] == cat
                }
                for split, recs in split_records.items()
            }
            if (
                split_prompts["train"] & split_prompts["validation"]
                or split_prompts["train"] & split_prompts["test"]
                or split_prompts["validation"] & split_prompts["test"]
            ):
                raise BenchmarkError(f"v2 prompt overlap across splits in category {cat}")
        for split in ("validation", "test"):
            if any("formal_target" in rec for rec in split_records[split]):
                raise BenchmarkError(f"formal_target must not appear in {split} split")

    return {
        "ok": True,
        "benchmark_id": manifest["benchmark_id"],
        "version": int(manifest.get("version", 1)),
        "split_counts": {split: len(records) for split, records in split_records.items()},
        "category_counts": dict(
            Counter(record["category"] for record in split_records["validation"])
        ),
        "manifest_sha256": sha256_file(manifest_path),
    }


def _symbolic_answer(record: dict) -> object:
    category, prompt = record["category"], record["prompt"]
    if category == "arithmetic":
        return exact_arithmetic(prompt).value
    if category == "linear_equations":
        return solve_linear_equation_text(prompt).value
    if category == "boolean_logic":
        return evaluate_boolean(prompt).value
    if category == "constraints":
        minimum, maximum = (int(part.strip()) for part in prompt.split("<=")[::2])
        return list(solve_integer_constraints(0, 20, ((">=", minimum), ("<=", maximum))).value)
    if category == "graph_paths":
        res = SymbolicExpert().answer(record["id"], prompt)
        if res.status == "ok":
            return res.answer
        route, middle = prompt.split(" via ")
        _, start, _, goal = route.split()
        nodes = [] if middle == "none" else middle.split(",")
        path = [start, *nodes, goal]
        graph = {node: (path[index + 1],) for index, node in enumerate(path[:-1])}
        graph[path[-1]] = ()
        return list(deterministic_bfs(graph, start, goal).value)
    if category == "deterministic_sequences":
        values = [int(part.strip()) for part in prompt.removesuffix(", ?").split(",")]
        return values[-1] + (values[-1] - values[-2])
    if category == "language_classification":
        return "positive" if prompt.startswith("bright") else "negative"
    raise BenchmarkError(f"no symbolic adapter for category: {category}")


def evaluate_benchmark(
    config_path: Path, root: Path, expert: str, split: str = "validation"
) -> dict:
    config = load_benchmark_config(config_path)
    manifest = yaml.safe_load(_manifest_path(root, config).read_text(encoding="utf-8"))
    records = _read_records(root, manifest, split)
    train_records = _read_records(root, manifest, "train")
    experts = core_experts(train_records=train_records, root=root)
    if expert not in experts:
        return {
            "expert": expert,
            "split": split,
            "status": "not_applicable",
            "reason": f"unknown expert {expert!r}",
        }
    adapter = experts[expert]
    correct = 0
    applicable = 0
    by_category: Counter[str] = Counter()
    for record in records:
        res = adapter.answer(record["id"], record["prompt"])
        if res.status == "ok":
            applicable += 1
            if res.answer == record["answer"]:
                correct += 1
                by_category[record["category"]] += 1
    if applicable == 0:
        return {
            "expert": expert,
            "split": split,
            "status": "not_applicable",
            "reason": "checkpoint not loaded for standalone neural expert",
        }
    return {
        "expert": expert,
        "split": split,
        "status": "scored",
        "samples": len(records),
        "applicable": applicable,
        "correct": correct,
        "accuracy": correct / len(records) if records else 0.0,
        "correct_by_category": dict(by_category),
    }


def evaluate_system(
    config_path: Path, root: Path, system: str, split: str = "validation"
) -> dict:
    if system != "router-plus-verifier":
        raise BenchmarkError(f"unsupported benchmark system: {system}")
    config = load_benchmark_config(config_path)
    manifest = yaml.safe_load(_manifest_path(root, config).read_text(encoding="utf-8"))
    records = _read_records(root, manifest, split)
    train_records = _read_records(root, manifest, "train")
    experts = core_experts(train_records=train_records, root=root)
    verified = 0
    rejected = 0
    traces = []
    for record in records:
        if infer_formal_spec(record["prompt"]) is not None:
            res = experts["symbolic"].answer(record["id"], record["prompt"])
            check = verify_inference_result(record["prompt"], res)
        elif record["category"] == "word_problems":
            res = experts["neuro-symbolic"].answer(record["id"], record["prompt"])
            check = verify_inference_result(record["prompt"], res)
        else:
            res = experts["wtable-lm"].answer(record["id"], record["prompt"])
            check = verify_candidate(record["id"], record["category"], record["prompt"], res.answer)
        verified += int(check.passed)
        rejected += int(check.status == "rejected")
        traces.append(
            {
                "task_id": record["id"],
                "status": check.status,
                "strength": check.strength,
                "reason": check.reason,
            }
        )
    return {
        "system": system,
        "split": split,
        "samples": len(records),
        "verified": verified,
        "rejected": rejected,
        "verification_rate": verified / len(records) if records else 0.0,
        "decision_trace": traces[:5],
    }
