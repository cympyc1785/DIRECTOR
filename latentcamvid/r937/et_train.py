"""(R937) 이 코드가 답하는 질문: E.T. (DIRECTOR ca_director) 를 공식 레시피 scratch 로 학습하면서 val 세트 loss 로 ckpt (top-2 + last) 를 고르려면 어떻게 돌리나.
DIRECTOR src/train.py (camera_generation/models/DIRECTOR@63fa652) 를 복사해 ModelCheckpoint 만 바꿨다 (원본 파일은 안 건드림):
  원본 = every_n_epochs=save_and_sample_every, save_top_k=-1 (전부 저장) → 여기 = monitor val/loss (min), save_top_k=+r937_topk (기본 2), save_last=True,
  every_n_epochs=save_and_sample_every. val 세트는 data_dir 의 mixed_test_split.txt (R937: et_dynpose_v6only_vlm_val500_r937 = val500).
나머지 (AdamW 1e-4 wd 0.1 · warmup 5000 + cosine → 0 over max_epochs×iters · EMA · batch 64) 는 configs 그대로.
실행: cd <DIRECTOR> && PYTHONPATH=<DIRECTOR> python -u <이 파일> data_dir=... dataset/standardization=v6onlyvlm diffuser/network/module=ca_director compnode=1g_1n ..."""
import os, sys
from copy import deepcopy
DIR = "/data1/cympyc1785/LatentCamVid/camera_generation/models/DIRECTOR"
sys.path.insert(0, DIR)
import hydra, torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from lightning.pytorch.loggers import WandbLogger
from lightning.pytorch.callbacks import ModelCheckpoint, LearningRateMonitor
from src.datasets.datamodule import Datamodule
from src.callbacks.fix_nans import FixNANinGrad
from utils.random_utils import set_random_seed
torch.set_float32_matmul_precision("medium")


@hydra.main(version_base="1.3", config_path=f"{DIR}/configs", config_name="config.yaml")
def main(config: DictConfig):
    OmegaConf.register_new_resolver("eval", eval)
    set_random_seed(config.seed)
    dict_config = OmegaConf.to_container(config, resolve=True)
    if config.log_wandb:
        logger = WandbLogger(entity=config.entity, project=config.project_name, name=config.xp_name, save_dir=config.log_dir)
        logger._wandb_init.update({"config": dict_config})
    elif config.get("csv_log_dir"):
        from lightning.pytorch.loggers import CSVLogger
        logger = CSVLogger(save_dir=config.csv_log_dir, name="smoke")
    else:
        logger = None
    ckdir = os.path.join(config.log_dir, "checkpoints_r937")
    checkpoint_callback = ModelCheckpoint(dirpath=ckdir, filename="ep{epoch:03d}-step{step}-val{val/loss:.5f}", auto_insert_metric_name=False,
                                          monitor="val/loss", mode="min", save_top_k=int(config.get("r937_topk", 2)), save_last=True,
                                          every_n_epochs=config.save_and_sample_every)
    callbacks = [checkpoint_callback, FixNANinGrad(monitor=["train/loss"]), LearningRateMonitor(logging_interval="step")]
    trainer = instantiate(config.trainer)(logger=logger, callbacks=callbacks)
    diffuser = instantiate(config.diffuser)
    dataset = instantiate(config.dataset)
    datamodule = Datamodule(deepcopy(dataset).set_split("train"), deepcopy(dataset).set_split("test"), config.batch_size, config.compnode.num_workers)
    print(f"[r937] ckpt dir {ckdir} · train {len(datamodule.train_dataset) if hasattr(datamodule, 'train_dataset') else '?'}", flush=True)
    trainer.fit(model=diffuser, datamodule=datamodule, ckpt_path=config.checkpoint_path)
    print(f"[r937] DONE best {checkpoint_callback.best_model_path} ({checkpoint_callback.best_model_score}) · last {checkpoint_callback.last_model_path}", flush=True)


if __name__ == "__main__":
    main()
