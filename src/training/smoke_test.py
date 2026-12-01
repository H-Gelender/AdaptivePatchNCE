from pathlib import Path

from src.training.train import load_opt, train


def run_smoke_test() -> None:
    opt = load_opt(
        Path("src/model/model_config.yaml"),
        Path("src/training/training_config.yaml"),
    )
    opt.n_epochs = opt.epoch_count
    opt.n_epochs_decay = 0
    train(opt, sample_limit=opt.batch_size)
    print("OK - Smoke test complet (train + validate) réussi sur 1 batch réel.")


if __name__ == "__main__":
    run_smoke_test()
