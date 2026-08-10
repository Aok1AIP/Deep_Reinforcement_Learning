def main():
    """Delegate to the Hydra training entry point."""
    from src.train import main as train_main

    train_main()


if __name__ == "__main__":
    main()
