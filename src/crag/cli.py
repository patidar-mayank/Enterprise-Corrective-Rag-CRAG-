import argparse
import logging

from crag.config import Settings
from crag.graph import build_crag_graph


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(
        description="Answer a question using the CRAG pipeline."
    )
    parser.add_argument(
        "question",
        nargs="+",
        help="Question to answer",
    )
    args = parser.parse_args()

    logging.info("Initializing the CRAG application...")
    app = build_crag_graph(Settings.from_env())
    logging.info("Starting the question-answering pipeline...")
    result = app.invoke({"question": " ".join(args.question)})

    print(f"VERDICT: {result['verdict']}")
    print(f"REASON: {result['reason']}")
    print(f"WEB_QUERY: {result.get('web_query', '')}")
    print(f"\nOUTPUT:\n{result['answer']}")
