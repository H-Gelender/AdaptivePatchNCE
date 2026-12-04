"""Sequential Optuna studies for CycleGAN, minimizing validation FID."""

import argparse
import copy
import csv
import gc
import hashlib
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import lightning.pytorch as pl
import optuna
import torch
import yaml
from lightning.pytorch.callbacks import Callback
from lightning.pytorch.loggers import CSVLogger
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock

from src.model.cyclegan.cycle_gan_model import CycleGANModel
from src.training.cyclegan.callbacks import CKACallback, GradientPlotCallback
from src.training.cyclegan.train import build_dataloaders, load_opt


STAGES = ("stage_1_global", "stage_2_schedule", "stage_3_local_losses", "stage_4_freeze")


def suggest_options(trial, base_options, search, stage):
    opt = copy.deepcopy(base_options)
    cfg = search[STAGES[stage - 1]]
    if stage == 1:
        opt.lr = trial.suggest_float("lr_g", *cfg["lr_g"], log=True)
        opt.lr_d = trial.suggest_float("lr_d", *cfg["lr_d"], log=True)
        opt.beta1 = trial.suggest_float("beta1", *cfg["beta1"])
        cycle = trial.suggest_float("lambda_cycle", *cfg["lambda_cycle"])
        opt.lambda_A = opt.lambda_B = cycle
        opt.lambda_embedding = trial.suggest_float("lambda_embedding", *cfg["lambda_embedding"], log=True)
        opt.global_losses["ssim"] = trial.suggest_float("ssim", *cfg["ssim"], log=True)
        opt.global_losses["content_consistency"] = trial.suggest_float("content_consistency", *cfg["content_consistency"])
        opt.accumulate_gradients = False
        for block in opt.blocks.values():
            block.update(lr=opt.lr, requires_grad=True, freeze_after_epoch=None)
    elif stage == 2:
        opt.accumulate_gradients = trial.suggest_categorical("accumulate_gradients", cfg["accumulate_gradients"])
        for name, block in opt.blocks.items():
            period = trial.suggest_categorical(f"{name}.period", cfg["periods"])
            raw = trial.suggest_int(f"{name}.phase_raw", *cfg["phase_raw"])
            multiplier = trial.suggest_float(f"{name}.lr_mult", *cfg["lr_mult"], log=True)
            block.update(period=period, phase=raw % period, lr=opt.lr * multiplier)
    elif stage == 3:
        for name, block in opt.blocks.items():
            loss = trial.suggest_categorical(f"{name}.loss", cfg["losses"])
            block["loss"] = loss
            block["loss_weight"] = (trial.suggest_float(f"{name}.loss_weight", *cfg["loss_weight"], log=True)
                                    if loss != "none" else 0.0)
    elif stage == 4:
        for name, block in opt.blocks.items():
            block["freeze_after_epoch"] = trial.suggest_categorical(f"{name}.freeze_after_epoch",
                                                                    cfg["freeze_after_epoch"])
    return opt


class FIDPruningCallback(Callback):
    """Prune on FID at validation epochs and retain the best feasible observation."""

    def __init__(self, trial, ssim_min):
        self.trial = trial
        self.ssim_min = ssim_min
        self.best = None

    def on_validation_end(self, trainer, pl_module):
        if trainer.sanity_checking:
            return
        values = {name: float(trainer.callback_metrics[f"val/{name}"].detach().cpu())
                  for name in ("fid", "ssim", "psnr", "wd")}
        if not all(math.isfinite(value) for value in values.values()):
            raise ValueError(f"Métriques non finies : {values}")
        epoch = trainer.current_epoch + 1
        self.trial.set_user_attr("last_validation", {"epoch": epoch, **values})
        if values["ssim"] < self.ssim_min:
            return
        self.trial.report(values["fid"], step=epoch)
        if self.best is None or values["fid"] < self.best["fid"]:
            self.best = {"epoch": epoch, **values}
            self.trial.set_user_attr("best_validation", self.best)
        if self.trial.should_prune():
            raise optuna.TrialPruned(f"Élagué à l'époque {epoch} sur le FID.")


def run_trial(trial, base_options, search, study_dir, stage):
    opt = suggest_options(trial, base_options, search, stage)
    opt.n_epochs, opt.n_epochs_decay = search["max_epochs"], 0
    opt.distribution_metrics = True
    opt.cka_enabled = search["cka_enabled"]
    opt.resume_from = None
    trial.set_user_attr("resolved_options", vars(opt))
    trial.set_user_attr("runtime", {"python": sys.version.split()[0], "torch": str(torch.__version__),
                                    "cuda": torch.version.cuda})
    pl.seed_everything(opt.seed, workers=True)
    train_loader, val_loader = build_dataloaders(opt, opt.sample_limit, search["validation_samples"])
    if len(val_loader.dataset) < 2:
        raise ValueError("Le FID nécessite au moins deux images de validation.")
    model = CycleGANModel(opt)
    logger = CSVLogger(save_dir=study_dir, name="trials", version=f"trial_{trial.number:04d}")
    best = FIDPruningCallback(trial, search["objective"]["constraint"]["ssim_min"])
    callbacks = [best, GradientPlotCallback()]
    if opt.cka_enabled:
        callbacks.append(CKACallback(opt.cka_max_samples, opt.cka_every_n_epochs, opt.cka_pool_size))
    trainer = pl.Trainer(max_epochs=opt.n_epochs, accelerator=opt.accelerator, devices=1, deterministic=True,
                         logger=logger, callbacks=callbacks, num_sanity_val_steps=0, enable_checkpointing=False,
                         check_val_every_n_epoch=search["eval_every_epochs"])
    try:
        trainer.fit(model, train_loader, val_loader)
        if best.best is None:
            raise optuna.TrialPruned("Aucune validation ne satisfait la contrainte SSIM.")
        trial.set_user_attr("log_dir", str(Path(logger.log_dir).resolve()))
        return best.best["fid"]
    finally:
        del trainer, model, train_loader, val_loader
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def export_results(study, study_dir):
    trials = study.trials
    parameter_names = sorted({key for trial in trials for key in trial.params})
    with (Path(study_dir) / "trials.csv").open("w", encoding="utf-8", newline="") as file:
        fields = ["trial", "state", "fid", "ssim", "psnr", "wd", "best_epoch",
                  *[f"param/{name}" for name in parameter_names]]
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for trial in trials:
            best = trial.user_attrs.get("best_validation", {})
            row = {"trial": trial.number, "state": trial.state.name, "fid": best.get("fid"),
                   "ssim": best.get("ssim"), "psnr": best.get("psnr"), "wd": best.get("wd"),
                   "best_epoch": best.get("epoch")}
            row.update({f"param/{name}": value for name, value in trial.params.items()})
            writer.writerow(row)


def make_storage(study_dir):
    study_dir = Path(study_dir)
    journal_path = study_dir / "study.log"
    if (study_dir / "study.db").exists() and not journal_path.exists():
        raise RuntimeError("Une étude SQLite existe déjà ici ; utilisez un autre study_name ou migrez-la explicitement.")
    filename = str(journal_path.resolve())
    return JournalStorage(JournalFileBackend(filename, lock_obj=JournalFileOpenLock(filename)))


def previous_options(root, stage, requested_trial=None):
    name = STAGES[stage - 2]
    directory = root / name
    if not (directory / "study.log").exists():
        raise ValueError(f"Étape précédente absente : exécuter d'abord {name}.")
    study = optuna.load_study(study_name=name, storage=make_storage(directory))
    if requested_trial is None:
        try:
            selected = study.best_trial
        except ValueError as exc:
            raise ValueError(f"Aucun essai terminé admissible dans {name}.") from exc
    else:
        selected = next((trial for trial in study.trials if trial.number == requested_trial), None)
        if selected is None or selected.state != optuna.trial.TrialState.COMPLETE:
            raise ValueError(f"L'essai {requested_trial} de {name} n'est pas terminé.")
    options = selected.user_attrs.get("resolved_options")
    if not isinstance(options, dict):
        raise ValueError("La configuration complète de l'essai précédent est absente.")
    return SimpleNamespace(**copy.deepcopy(options)), selected.number


def main():
    parser = argparse.ArgumentParser(description="Recherche Optuna séquentielle en quatre étapes.")
    parser.add_argument("--config", type=Path, default=Path("src/training/optuna_config.yaml"))
    parser.add_argument("--stage", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--n-trials", type=int, help="Nombre de nouveaux essais pour ce lancement")
    parser.add_argument("--from-trial", type=int, help="Essai terminé de l'étape précédente ; meilleur FID par défaut")
    parser.add_argument("--retry-interrupted", action="store_true",
                        help="Relancer les essais restés RUNNING ; à utiliser seulement si aucun autre processus ne tourne")
    args = parser.parse_args()
    with args.config.open(encoding="utf-8") as file:
        search = yaml.safe_load(file)
    n_trials = args.n_trials if args.n_trials is not None else search[STAGES[args.stage - 1]]["n_trials"]
    if (n_trials < 1 or search["eval_every_epochs"] < 1 or search["max_epochs"] < search["eval_every_epochs"]
            or search["validation_samples"] < 2 or search["patience"] is not None
            or search["pruner"]["type"] != "median" or search["objective"]["metric"] != "fid"):
        parser.error("Budget ou configuration invalide : patience doit être null, pruner median et objectif fid.")
    if args.stage == 1 and args.from_trial is not None:
        parser.error("--from-trial n'est disponible qu'à partir de l'étape 2.")
    root = Path("outputs/optuna") / search["study_name"]
    name = STAGES[args.stage - 1]
    study_dir = root / name
    study_dir.mkdir(parents=True, exist_ok=True)
    pruner = optuna.pruners.MedianPruner(n_warmup_steps=search["pruner"]["n_warmup_steps"])
    storage = make_storage(study_dir)
    study = optuna.create_study(study_name=name, storage=storage, load_if_exists=True,
                                direction="minimize", pruner=pruner)
    # A fresh sampler with the original seed would replay startup suggestions on every resume.
    study.sampler = optuna.samplers.TPESampler(seed=search["sampler_seed"] + len(study.trials))
    parent = None
    if args.stage == 1:
        options = load_opt(Path("src/model/model_config.yaml"), Path("src/training/training_config.yaml"))
    else:
        existing_parent = study.user_attrs.get("parent_trial")
        if existing_parent is not None and args.from_trial is not None and existing_parent != args.from_trial:
            raise ValueError("Cette étape utilise déjà un autre essai parent ; choisir un nouveau study_name.")
        requested = existing_parent if existing_parent is not None else args.from_trial
        options, parent = previous_options(root, args.stage, requested)
    stable_search = copy.deepcopy(search)
    for stage_name in STAGES:
        stable_search[stage_name].pop("n_trials", None)
    fingerprint = hashlib.sha256(json.dumps({"search": stable_search, "options": vars(options), "parent": parent},
                                             sort_keys=True).encode()).hexdigest()
    previous = study.user_attrs.get("configuration_sha256")
    if previous is not None and previous != fingerprint:
        raise ValueError("La configuration a changé : utiliser un nouveau study_name pour préserver la comparabilité.")
    study.set_user_attr("configuration_sha256", fingerprint)
    study.set_user_attr("search_config", search)
    study.set_user_attr("base_options", vars(options))
    study.set_user_attr("parent_trial", parent)
    if args.retry_interrupted:
        running = [trial for trial in study.trials if trial.state == optuna.trial.TrialState.RUNNING]
        for interrupted in running:
            study.enqueue_trial(interrupted.params, user_attrs={"retry_of": interrupted.number})
            study.tell(interrupted.number, state=optuna.trial.TrialState.FAIL)
            print(f"Essai interrompu {interrupted.number} marqué en échec et remis en attente avec ses paramètres.")
    try:
        study.optimize(lambda trial: run_trial(trial, options, search, study_dir, args.stage), n_trials=n_trials,
                       catch=(torch.cuda.OutOfMemoryError,))
    finally:
        export_results(study, study_dir)
    try:
        best = study.best_trial
    except ValueError:
        print(f"Aucun essai admissible terminé dans {study_dir}.")
        return
    (study_dir / "best_options.json").write_text(json.dumps(best.user_attrs["resolved_options"], indent=2,
                                                             ensure_ascii=False), encoding="utf-8")
    print(f"Étape {args.stage} : meilleur essai {best.number}, FID {best.value:.4f} ; résultats : {study_dir}")


if __name__ == "__main__":
    main()
