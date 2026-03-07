import sys

from sales_copilot.config import Settings
from sales_copilot.routers.intent_router import IntentRouter
from transformers.utils import logging


def main() -> None:
    """
    Entry point for the Sales Conversational AI Copilot CLI.
    """
    logging.set_verbosity_error()
    settings = Settings()
    router = IntentRouter(settings=settings)

    print("Sales Conversational AI Copilot CLI")
    print("Type 'help' for commands, 'exit' to quit.\n")

    while True:
        try:
            raw = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if not raw:
            continue

        if raw.lower() in {"exit", "quit"}:
            print("Goodbye.")
            break

        if raw.lower() in {"help", "h", "?"}:
            print("Commands:")
            print("  list calls")
            print("  ingest <file_path>")
            print("  summarise <call_id or summary query>")
            print("  ask <question>")
            print("  exit")
            continue

        try:
            output = router.handle_command(raw)
            if output:
                print(output)
        except Exception as exc:  # pragma: no cover - defensive
            print(f"Error: {exc}", file=sys.stderr)


if __name__ == "__main__":
    main()
