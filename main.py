"""Financial filings analyst.

python main.py ingest                     load, chunk and embed every report (once)
python main.py ask "question"             retrieve and answer
python main.py eval                       compare the search methods on the test set
python main.py eval --answers             write and grade every answer
python -m uvicorn app:app                 start the web app
"""
import argparse
import sys
from pathlib import Path

from rag.search import MODES

EVALS = Path(__file__).parent / "evals"


def ask(question: str, k: int, mode: str) -> None:
    from rag.pipeline import Pipeline

    pipeline = Pipeline()
    answer = pipeline.ask(question, k, mode)
    print("Retrieved:")
    for chunk in answer.chunks:
        print(f"  {pipeline.labels[chunk.doc]}, p. {chunk.page}: {' '.join(chunk.text.split())[:80]}...")
    print(f"\n{answer.text}")
    if answer.unsupported:
        print(f"\nWARNING: cites pages that were not retrieved: {answer.unsupported}")


def evaluate(k: int, mode: str, with_answers: bool) -> None:
    from rag import evaluate as ev
    from rag.pipeline import Pipeline

    questions = ev.load_questions(EVALS)
    pipeline = Pipeline()
    if not with_answers:
        print(ev.compare_modes(pipeline, questions, MODES))
        return
    results = ev.run(questions, pipeline, k, mode)
    print(ev.report(results))
    ev.save_answers(results, EVALS / "latest_run.json")
    print(f"Full answers: {EVALS / 'latest_run.json'}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles can fail on PDF symbols
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("ingest")
    ask_parser = commands.add_parser("ask")
    ask_parser.add_argument("question")
    eval_parser = commands.add_parser("eval")
    eval_parser.add_argument("--answers", action="store_true", help="write and grade answers")
    for command in (ask_parser, eval_parser):
        command.add_argument("-k", type=int, default=5, help="how many chunks to give the model")
        command.add_argument("--mode", choices=MODES, default="planned")
    args = parser.parse_args()

    from rag.gemini import GeminiUnavailable

    try:
        if args.command == "ingest":
            from rag.pipeline import ingest

            ingest()
        elif args.command == "ask":
            ask(args.question, args.k, args.mode)
        else:
            evaluate(args.k, args.mode, args.answers)
    except GeminiUnavailable as error:
        raise SystemExit(str(error))


if __name__ == "__main__":
    main()
