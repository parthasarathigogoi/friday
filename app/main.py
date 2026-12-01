"""Interactive local terminal chat for PARTHA AI."""

from __future__ import annotations

import argparse
from pathlib import Path

from app.assistant import ParthaAI


def main() -> None:
    parser = argparse.ArgumentParser(description="Start the local PARTHA AI terminal assistant.")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/best.pt"))
    parser.add_argument("--knowledge", type=Path, default=Path("data/personal_profile.json"))
    parser.add_argument("--history", type=int, default=20, help="Maximum remembered user/assistant turns.")
    arguments = parser.parse_args()
    assistant = ParthaAI(arguments.checkpoint, arguments.knowledge, arguments.history)
    print("PARTHA AI local assistant. Commands: help, clear, exit, quit.")
    if assistant.initialization_error:
        print(assistant.initialization_error)
    while True:
        try:
            message = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if message.casefold() in {"exit", "quit"}:
            break
        if message.casefold() == "clear":
            assistant.clear_history()
            print("Conversation history cleared.")
            continue
        if message.casefold() == "help":
            print("Ask a personal-profile question, a general prompt, or use clear / exit / quit.")
            continue
        response = assistant.process_message(message)
        print(f"PARTHA AI [{response.confidence}]> {response.answer}")


if __name__ == "__main__":
    main()
