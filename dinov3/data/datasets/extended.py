# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

from typing import Any, Tuple

from torchvision.datasets import VisionDataset

from .decoders import Decoder, ImageDataDecoder, TargetDecoder



# import logging
# # Configure the logger
# logger = logging.getLogger(__name__)
# logger.setLevel(logging.INFO)
# handler = logging.StreamHandler()
# formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
# handler.setFormatter(formatter)
# logger.addHandler(handler)

class ExtendedVisionDataset(VisionDataset):
    def __init__(
        self,
        image_decoder: Decoder = ImageDataDecoder,
        target_decoder: Decoder = TargetDecoder,
        *args,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)  # type: ignore
        self.image_decoder = image_decoder
        self.target_decoder = target_decoder

    def get_image_data(self, index: int) -> bytes:
        raise NotImplementedError

    def get_target(self, index: int) -> Any:
        raise NotImplementedError

    # def __getitem__(self, index: int) -> Tuple[Any, Any]:
    #     try:
    #         image_data = self.get_image_data(index)
    #         image = self.image_decoder(image_data).decode()
    #     except Exception as e:
    #         raise RuntimeError(f"can not read image for sample {index}") from e
    #     target = self.get_target(index)
    #     target = self.target_decoder(target).decode()

    #     if self.transforms is not None:
    #         image, target = self.transforms(image, target)

    #     return image, target
    def __getitem__(self, index: int) -> Tuple[Any, Any]:
        try:
            image = self.get_image_data(index)
            #image = torch.from_numpy(image_data).float()
            #image = image.permute(2, 0, 1)
            #logger.info(f"in extend.py 11111 image: {image.size} {image.shape} {image.max()} {self.transforms}")
        except Exception as e:
            raise RuntimeError(f"Cannot read image for sample {index}") from e
        target = self.get_target(index)
        target = TargetDecoder(target).decode()
        #logger.info(f"in extend.py 11111 transform: {self.transforms}")
        if self.transforms is not None:
            image, target = self.transforms(image, target)
        return image, target

    def __len__(self) -> int:
        raise NotImplementedError

    def __len__(self) -> int:
        raise NotImplementedError
