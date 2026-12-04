from pathlib import Path

from src.training.cyclegan.train import load_opt, train


if __name__ == "__main__":
    opt = load_opt(Path("src/model/model_config.yaml"), Path("src/training/training_config.yaml"))
    opt.num_workers = 0
    train(opt, sample_limit=opt.batch_size, fast_dev_run=True)
    print("OK - Smoke test complet (train + validation) réussi sur un batch réel.")
