import os
import time
import torch
import pytorch_lightning as pl
from victims.base import BaseProcess
from torch.utils.data import DataLoader
from pytorch_lightning import callbacks
from pytorch_lightning.loggers import TensorBoardLogger
from utils.utils import AverageMeter, accuracy, import_class, unnormalize
from utils.output import ansi


class Classifier(BaseProcess):
    def __init__(self, cfg) -> None:
        super().__init__(cfg)

        # load model
        self.model = self._load_model()
        self.model = self.model.cuda()
        
        # load criterion
        self.criterion = torch.nn.CrossEntropyLoss()

        # load attack method
        attack_method = '.'.join(['attacks', self.cfg.attack.lower(), self.cfg.attack])
        self.attacker = import_class(attack_method)(self.cfg)

        # load data
        self.train_loader, self.ori_test_loader, self.poi_test_loader = self._load_data()
        
        # init global variable
        self.top1_meter = AverageMeter()
        self.poi_top1_meter = AverageMeter()
        self.validation_outputs = []  # 新增，用于保存validation_step的outputs
        self.train_outputs = []  # 新增：用于保存每个batch的loss

    def _print_info(self):
        print('-' * 50)
        print("Datast: {}".format(self.cfg.dataset))
        print("Model: {}".format(self.cfg.model))
        print("Attack: {}".format(self.cfg.attack))
        print('-' * 50)

    def _load_data(self):
        # load data
        dataset = self.attacker.get_poisoned_data(train=True, p=self.cfg.percentage)
        train_loader = DataLoader(dataset=dataset, batch_size=self.cfg.bs, num_workers=8, shuffle=True, persistent_workers=True)
        
        dataset = self.attacker.get_poisoned_data(train=False, p=0)
        ori_test_loader = DataLoader(dataset=dataset, batch_size=self.cfg.bs, num_workers=8, shuffle=False, persistent_workers=True)
        
        dataset = self.attacker.get_poisoned_data(train=False, p=1)
        poi_test_loader = DataLoader(dataset=dataset, batch_size=self.cfg.bs, num_workers=8, shuffle=False, persistent_workers=True)
        
        return train_loader, ori_test_loader, poi_test_loader
    
    def _sample_images(self, img_data, step):
        mean = (0.49139968, 0.48215827, 0.44653124)
        std = (0.24703233, 0.24348505, 0.26158768)

        mean = torch.tensor(list(mean))
        std = torch.tensor(list(std))

        for data in img_data:
            if data['step'] == step or data['step'] == -1:
                name, img = data['name'], data['img']
                img = unnormalize(img, mean, std)
                self.logger.experiment.add_image(name, img, step, dataformats='NCHW')
    
    def training_step(self, batch, batch_idx):
        images, labels = batch
        output = self.model(images)
        loss = self.criterion(output, labels)
        # 保存loss到train_outputs
        self.train_outputs.append({"loss": loss})
        return {"loss": loss}

    def on_train_epoch_start(self):
        self.train_outputs = []  # 每轮epoch开始时清空

    def on_train_epoch_end(self):
        # 收集loss
        if len(self.train_outputs) > 0:
            loss = self.collect_outputs(self.train_outputs, ['loss'])[0]
            batch_num = len(self.train_outputs)
            loss = sum(loss).item() / batch_num
        else:
            loss = 0

        if self.cfg.enable_tb:
            self.log("loss", loss, sync_dist=True, on_epoch=True)
    
    def on_validation_epoch_start(self):
        self.top1_meter.reset()
        self.poi_top1_meter.reset()
        self.validation_outputs = []  # 每轮epoch开始时清空

    def validation_step(self, batch, batch_idx, dataloader_idx):
        images, labels = batch
        output = self.model(images)
        loss = self.criterion(output, labels)
        acc1, _ = accuracy(output, labels, topk=(1, 5))

        if dataloader_idx == 0:
            self.top1_meter.update(acc1[0], labels.shape[0])
        else:
            self.poi_top1_meter.update(acc1[0], labels.shape[0])

        if self.global_rank == 0 and batch_idx == self.cfg.sample_batch:
            name = "ori_images" if dataloader_idx == 0 else "poi_images"
            self._sample_images([{
                "name": name, "img": images[:8].cpu(), "step":0
            }], self.current_epoch)

        # 保存loss到validation_outputs
        if len(self.validation_outputs) <= dataloader_idx:
            self.validation_outputs.append([])
        self.validation_outputs[dataloader_idx].append({"loss": loss})

        return {"loss": loss}

    def on_validation_epoch_end(self):
        # 只收集第一个dataloader的loss
        if len(self.validation_outputs) > 0:
            outputs = self.validation_outputs
            loss = self.collect_outputs(outputs[0], ['loss'])[0]
            batch_num = len(outputs[0])
            loss = sum(loss).item() / batch_num
        else:
            loss = 0

        if self.cfg.enable_tb:
            self.log("val_loss", loss, prog_bar=True, on_epoch=True, sync_dist=True)
            self.log('top1', self.top1_meter.avg, on_epoch=True, sync_dist=True)
            self.log('poi_top1', self.poi_top1_meter.avg, on_epoch=True, sync_dist=True)

        if self.global_rank == 0:
            print('{yellow}Clean Acc@1{reset}: {:.5f}'.format(self.top1_meter.avg, **ansi))
            print('{red}Poisoned Acc@1{reset}: {:.5f}'.format(self.poi_top1_meter.avg, **ansi))

    def on_test_epoch_start(self):
        self.top1_meter.reset()
        self.poi_top1_meter.reset()
        self.test_outputs = []

    def test_step(self, batch, batch_idx, dataloader_idx):
        images, labels = batch
        output = self.model(images)
        acc1, _ = accuracy(output, labels, topk=(1, 5))

        if dataloader_idx == 0:
            self.top1_meter.update(acc1[0], labels.shape[0])
        else:
            self.poi_top1_meter.update(acc1[0], labels.shape[0])

        # 可选：收集输出
        if len(self.test_outputs) <= dataloader_idx:
            self.test_outputs.append([])
        self.test_outputs[dataloader_idx].append({"acc1": acc1[0]})

        return None

    def on_test_epoch_end(self):
        if self.global_rank == 0:
            print('{yellow}Clean Acc@1{reset}: {:.5f}'.format(self.top1_meter.avg, **ansi), end='\n\n')
            print('{red}Poisoned Acc@1{reset}: {:.5f}'.format(self.poi_top1_meter.avg, **ansi), end='\n\n')


def update_cfg(cfg, new_cfg):
    for key, val in new_cfg.items():
        cfg.__setattr__(key, val)
    return cfg


def run(cfg):

    cur_time = time.strftime('%y-%m-%d-%H-%M-%S', time.localtime())

    model_name = '{}_{}_{}_{}'.format(cfg.dataset, cfg.model, cur_time, cfg.trial)
    ckpt_path = os.path.join(cfg.ckpt_path, cfg.attack, model_name)
    log_path = os.path.join(cfg.log_path, cfg.attack, model_name)

    cfg = update_cfg(cfg, {"ckpt_path": ckpt_path, "log_path": log_path})
    classifier = Classifier(cfg)

    if cfg.train:
        checkpoint_callback = callbacks.ModelCheckpoint(
            monitor='top1',
            dirpath=cfg.ckpt_path,
            save_last=True,
            mode='max')

        tb_logger = TensorBoardLogger(cfg.log_path) if cfg.enable_tb else None

        trainer = pl.Trainer(
            devices=len(cfg.device),
            accelerator='gpu',
            max_epochs=cfg.epochs,
            log_every_n_steps=30,
            check_val_every_n_epoch=cfg.every_n_epoch,
            callbacks=[checkpoint_callback],
            logger=tb_logger,
        )
        trainer.fit(model=classifier, train_dataloaders=classifier.train_loader, 
                    val_dataloaders=[classifier.ori_test_loader, classifier.poi_test_loader])

    else:
        trainer = pl.Trainer(
            devices=1,
            accelerator='gpu',
        )
        trainer.test(model=classifier, ckpt_path=cfg.ckpt, 
                    dataloaders=[classifier.ori_test_loader, classifier.poi_test_loader])
