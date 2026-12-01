.PHONY: preprocess vis train all test

preprocess:
	@echo "Preprocessing BCI dataset..."
	uv run python -m src.preprocessing.preprocessing

vis:
	@echo "Visualizing raw and tiled images..."
	uv run python -m src.preprocessing.vis

train:
	@echo "Training CycleGAN..."
	uv run python -m src.training.train

test:
	@echo "Training CycleGAN with small dataset..."
	uv run python -m src.training.smoke_test
all: preprocess test train