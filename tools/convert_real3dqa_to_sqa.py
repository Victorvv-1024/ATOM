import argparse
import json
from pathlib import Path


def convert_jsonl(input_file: Path, output_dir: Path) -> tuple[Path, Path]:
    questions = []
    annotations = []
    with input_file.open() as f:
        for line in f:
            row = json.loads(line)
            question_id = row["question_id"]
            questions.append(
                dict(
                    scene_id=row["scene_id"],
                    situation=row["situation"],
                    alternative_situation=row.get("alternative_situation", []),
                    question=row["question"],
                    question_id=question_id,
                )
            )
            annotations.append(
                dict(
                    scene_id=row["scene_id"],
                    question_type=row.get("question_type", "N/A"),
                    answer_type="other",
                    question_id=question_id,
                    answers=[
                        dict(
                            answer=row["answer"],
                            answer_confidence="yes",
                            answer_id=1,
                        )
                    ],
                    rotation=row["rotation"],
                    position=row["position"],
                )
            )

    output_dir.mkdir(parents=True, exist_ok=True)
    stem = input_file.stem
    question_file = output_dir / f"{stem}_questions_scannetv2.json"
    answer_file = output_dir / f"{stem}_annotations_scannetv2.json"
    with question_file.open("w") as f:
        json.dump(dict(questions=questions), f, indent=2)
    with answer_file.open("w") as f:
        json.dump(dict(annotations=annotations), f, indent=2)
    return question_file, answer_file


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", default="data/real3dqa/data/test")
    parser.add_argument("--output-dir", default="data/real3dqa/converted/sqa")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    for input_file in sorted(input_dir.glob("*.jsonl")):
        question_file, answer_file = convert_jsonl(input_file, output_dir)
        print(f"{input_file.name}: {question_file} {answer_file}")


if __name__ == "__main__":
    main()
