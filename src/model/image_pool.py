import random

import torch


class ImagePool:
    """Replay buffer for generated images used to train the discriminators."""

    def __init__(self, pool_size):
        self.pool_size = pool_size
        self.images = []

    @property
    def num_imgs(self):
        return len(self.images)

    def query(self, images):
        if self.pool_size == 0:
            return images

        batch = []
        for image in images.detach():
            image = image.unsqueeze(0)
            if self.num_imgs < self.pool_size:
                self.images.append(image)
            elif random.uniform(0, 1) > 0.5:
                index = random.randint(0, self.pool_size - 1)
                image, self.images[index] = self.images[index].clone(), image
            batch.append(image)
        return torch.cat(batch)
