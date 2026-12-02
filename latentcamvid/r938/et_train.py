"""(R938) 이 코드가 답하는 질문: E.T. (DIRECTOR ca_director) 를 공식 유효 배치 128 (= 2 GPU × 64) 로 1 GPU 에서 batch 64 × grad accumulation 2 로 학습하려면 무엇을 고쳐야 하나.
tmp/r937/et_train.py (val/loss top-2 + last) 를 그대로 쓰고, accumulation 에서 어긋나는 두 곳만 monkeypatch 한다 (DIRECTOR 원본 파일은 안 건드림):
  1) lr: 원본 total_steps = max_epochs × len(train_dataloader) (= micro-batch 수) 인데 scheduler.step(global_step) 은 optimizer step 수
     → accumulation 2 면 cosine 이 절반에서 끝난다 (lr 0.5×). 여기서는 total_steps = max_epochs × ceil(len / acc). warmup 5000 = optimizer step 그대로.
  2) EMA: 원본 on_after_backward 마다 ema.update() → micro-batch 마다 2 번. 여기서는 accumulation 중이 아닐 때 (= optimizer step 직전 backward) 만.
[etss] +backup_epochs="100,150,200" 를 주면 그 epoch (완료 수 기준, current_epoch+1) 끝에 <log_dir>/backup_ckpt/ep{N}.ckpt 를 따로 저장한다
  (ModelCheckpoint top-k 관리 밖이라 지워지지 않음; +backup_dir 로 위치 변경). 주지 않으면 예전 그대로.
accumulation 수는 trainer.accumulate_grad_batches (+trainer.accumulate_grad_batches=2 로 준다; 기본 1 이면 원본과 같다).
실행: cd <DIRECTOR> && PYTHONPATH=<DIRECTOR> python -u <이 파일> data_dir=... dataset/standardization=v6onlyvlm_A diffuser/network/module=ca_director compnode=1g_1n +trainer.accumulate_grad_batches=2 ..."""
import math, os, sys
from copy import deepcopy
DIR = "/data1/cympyc1785/LatentCamVid/camera_generation/models/DIRECTOR"
sys.path.insert(0, DIR)
import hydra, torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from lightning.pytorch.callbacks import Callback, ModelCheckpoint, LearningRateMonitor
from src.datasets.datamodule import Datamodule
from src.callbacks.fix_nans import FixNANinGrad
from src.training.diffuser import Diffuser
from utils.random_utils import set_random_seed
torch.set_float32_matmul_precision("medium")
EMA_CALLS = [0]


def _configure_optimizers(self):
    optimizer = self.optimizer_fn(params=self.net.parameters())
    self.learning_rate = optimizer.param_groups[0]["lr"]
    acc = int(self.trainer.accumulate_grad_batches)
    total_steps = self.trainer.max_epochs * math.ceil(len(self.trainer.datamodule.train_dataloader()) / acc)
    print(f"[r938] lr schedule: total_steps {total_steps} optimizer steps (acc {acc}) · warmup {getattr(self.lr_scheduler_fn, 'keywords', {}).get('warmup_steps')}", flush=True)
    scheduler = self.lr_scheduler_fn(optimizer=optimizer, total_steps=total_steps)
    return [optimizer], [{"scheduler": scheduler, "interval": "step"}]


def _on_after_backward(self):
    if not self.trainer.fit_loop._should_accumulate():
        self.ema.update(); EMA_CALLS[0] += 1


class EpochBackup(Callback):
    """[etss] 지정 epoch (완료 수) 끝에 별도 폴더로 ckpt 저장 — top-k 회전에 안 지워진다."""
    def __init__(self, epochs, dirpath):
        self.epochs, self.dirpath = set(epochs), dirpath

    def on_train_epoch_end(self, trainer, pl_module):
        n = trainer.current_epoch + 1
        if n in self.epochs:
            os.makedirs(self.dirpath, exist_ok=True)
            f = os.path.join(self.dirpath, f"ep{n:03d}.ckpt")
            trainer.save_checkpoint(f)
            if trainer.is_global_zero:
                print(f"[etss] backup ckpt epoch {n} (global_step {trainer.global_step}) → {f}", flush=True)


Diffuser.configure_optimizers = _configure_optimizers
Diffuser.on_after_backward = _on_after_backward


@hydra.main(version_base="1.3", config_path=f"{DIR}/configs", config_name="config.yaml")
def main(config: DictConfig):
    OmegaConf.register_new_resolver("eval", eval)
    set_random_seed(config.seed)
    dict_config = OmegaConf.to_container(config, resolve=True)
    if config.log_wandb:
        from lightning.pytorch.loggers import WandbLogger
        logger = WandbLogger(entity=config.entity, project=config.project_name, name=config.xp_name, save_dir=config.log_dir)
        logger._wandb_init.update({"config": dict_config})
    elif config.get("csv_log_dir"):
        from lightning.pytorch.loggers import CSVLogger
        logger = CSVLogger(save_dir=config.csv_log_dir, name="smoke")
    else:
        logger = None
    ckdir = os.path.join(config.log_dir, "checkpoints_r938")
    checkpoint_callback = ModelCheckpoint(dirpath=ckdir, filename="ep{epoch:03d}-step{step}-val{val/loss:.5f}", auto_insert_metric_name=False,
                                          monitor="val/loss", mode="min", save_top_k=int(config.get("r937_topk", 2)), save_last=True,
                                          every_n_epochs=config.save_and_sample_every)
    callbacks = [checkpoint_callback, FixNANinGrad(monitor=["train/loss"]), LearningRateMonitor(logging_interval="step")]
    if config.get("backup_epochs"):                                  # [etss]
        be = config.backup_epochs
        eps = [int(x) for x in (be if not isinstance(be, (str, int)) else str(be).replace(" ", "").split(",")) if str(x)]   # [100,150,200] 또는 "100,150,200"
        bdir = config.get("backup_dir") or os.path.join(config.log_dir, "backup_ckpt")
        callbacks.append(EpochBackup(eps, bdir)); print(f"[etss] backup epochs {eps} → {bdir}", flush=True)
    trainer = instantiate(config.trainer)(logger=logger, callbacks=callbacks)
    diffuser = instantiate(config.diffuser)
    dataset = instantiate(config.dataset)
    datamodule = Datamodule(deepcopy(dataset).set_split("train"), deepcopy(dataset).set_split("test"), config.batch_size, config.compnode.num_workers)
    print(f"[r938] ckpt dir {ckdir} · std {config.dataset.standardization.name} · acc {trainer.accumulate_grad_batches} · data {config.data_dir}", flush=True)
    trainer.fit(model=diffuser, datamodule=datamodule, ckpt_path=config.checkpoint_path)
    print(f"[r938] DONE global_step {trainer.global_step} · ema updates {EMA_CALLS[0]} · lr_end {trainer.optimizers[0].param_groups[0]['lr']:.3e} · "
          f"best {checkpoint_callback.best_model_path} ({checkpoint_callback.best_model_score}) · last {checkpoint_callback.last_model_path}", flush=True)


if __name__ == "__main__":
    main()
