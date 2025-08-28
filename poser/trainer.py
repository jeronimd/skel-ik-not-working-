import os
import random
import time
from pathlib import Path

import debugpy
import numpy as np
import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger

from poser.dataset import BaseDataModule
from poser.model import ProtoResModel
from utils.path_manager import PathManager

torch.autograd.set_detect_anomaly(True)


def run(version_name, batch_size, max_epochs, num_workers=4, persistent_workers=True, resume_path=None):
    if torch.cuda.is_available():
        print("\033[92m", "Using CUDA.", "\033[0m", sep="")
    else:
        print("\033[93m", "CUDA not available!", "\033[0m", sep="")
        exit(0)

    start_time = time.time()
    print(f"Training started at: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(start_time))}")

    rnd_seed = 42
    random.seed(rnd_seed)
    np.random.seed(rnd_seed)
    torch.manual_seed(rnd_seed)

    path_manager = PathManager()
    logger = TensorBoardLogger(save_dir=f"{path_manager.models_path}/{version_name}", name="")
    model_checkpoint = ModelCheckpoint(dirpath=logger.log_dir + '/checkpoints', save_top_k=1, monitor=None, mode="min")

    data_module = BaseDataModule(batch_size, num_workers, persistent_workers)
    model = ProtoResModel()
    trainer = pl.Trainer(logger=[logger], callbacks=[model_checkpoint], accelerator='auto', devices=1, max_epochs=max_epochs, gradient_clip_val=1.0)

    if resume_path:
        resume_path = Path(path_manager.models_path) / version_name / resume_path

    trainer.fit(
        model,
        datamodule=data_module,
        ckpt_path=resume_path
    )

    if os.name == "nt":  # Play a beep sound using Windows Library
        [__import__("winsound").Beep(1000, 250) for _ in range(3)]  # pylint: disable=expression-not-assigned

    end_time = time.time()
    print(f"Training ended at: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(end_time))}")
    total_time = end_time - start_time
    total_time_str = time.strftime('%H:%M:%S', time.gmtime(total_time))
    print(f"Total training time: {total_time_str}")


if __name__ == '__main__':
    if os.environ.get('PL_WORKER_ID') is None:
        try:
            debugpy.listen(("0.0.0.0", 5678))
            print("\033[93m", "Debugpy is listening for connections...", "\033[0m", sep="")
            # debugpy.wait_for_client()
            # print("Debugger attached!")
        except RuntimeError as e:
            print("\033[93m", f"Debugpy setup failed: {e}", "\033[0m", sep="")

    run(
        version_name="rot_eff_prob",  # ti_centroid

        # batch_size=1024,
        batch_size=512,
        # batch_size=256,
        # batch_size=128,
        # batch_size=1,

        # max_epochs=-1,
        max_epochs=2000,
        # max_epochs=1000,
        # max_epochs=300,
        # max_epochs=100,
        # max_epochs=50,
        # max_epochs=25,
        # max_epochs=2,

        # num_workers=0,
        # persistent_workers=False,

        # resume_path="version_0/checkpoints/epoch=263-step=26136.ckpt"
    )

# python -m poser.trainer
# python -m poser.trainer > training_output.log 2>&1

# tensorboard --logdir=poser\models
# http://localhost:6006/
