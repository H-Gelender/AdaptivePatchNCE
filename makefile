.PHONY: preprocess vis train all optuna

preprocess:
	@echo "Preprocessing BCI dataset..."
	uv run python -m src.preprocessing.preprocessing

vis:
	@echo "Visualizing raw and tiled images..."
	uv run python -m src.preprocessing.vis

train:
	@echo "Training CycleGAN..."
	uv run python -m src.training.cyclegan.train

optuna:
	uv run python -m src.training.cyclegan.optuna_search --stage $(if $(STAGE),$(STAGE),1) $(OPTUNA_ARGS)

all: preprocess train
